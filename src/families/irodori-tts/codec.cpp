#include "codec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "error.h"
#include "npu-pipe.h"

namespace irodori {

/*
 * Activations are channel-first ([channels, samples], ne0 = channels), so a convolution of width K runs as
 * K matrix products, one per tap, over views of its input shifted in time. A strided convolution of width
 * 2s cuts its input into frames of s samples, which a reshape of the channel-first layout gives for free,
 * and runs as two matrix products over consecutive frames. A transposed convolution of width 2s and stride
 * s padded by s / 2 runs as one matrix product that gives every tap of every input frame; an output frame
 * is then the middle s taps of its own input frame plus the last s / 2 taps of the frame before it (in its
 * first half) and the first s / 2 taps of the frame after it (in its second half).
 */

namespace {

struct Convolutions {
    Graph & g;
    const ModelFile & m;

    ggml_context * ctx() const { return g.ctx(); }

    /** `x` with `left` and `right` samples of silence around it. */
    ggml_tensor * pad(ggml_tensor * x, int64_t left, int64_t right) {
        if (left > 0) x = ggml_concat(ctx(), g.zeros(x->ne[0], left), x, 1);
        if (right > 0) x = ggml_concat(ctx(), x, g.zeros(x->ne[0], right), 1);
        return x;
    }

    /** A stride-1 convolution with symmetric padding; weight ne = [in, out, k]. */
    ggml_tensor * conv(ggml_tensor * x, const std::string & name, int dilation = 1) {
        ggml_tensor * w = m.tensor(name + ".weight");
        const int64_t in = w->ne[0], out = w->ne[1], k_width = w->ne[2], t = x->ne[1];
        ggml_tensor * y = nullptr;
        if (in == 1) {
            // The waveform's convolution reads one channel, so each tap is the samples times a column of weights.
            // Vulkan's matrix product rounds its activations to half precision, whose noise fills the band above a
            // recording made at a lower rate, to which the encoder is sensitive; products of the samples by each tap's
            // weights keep float32 on every backend.
            const int64_t p = (k_width - 1) * dilation / 2;
            ggml_tensor * xp = ggml_repeat_4d(ctx(), pad(x, p, p), out, t + 2 * p, 1, 1);
            for (int64_t k = 0; k < k_width; k++) {
                ggml_tensor * wk = ggml_view_2d(ctx(), w, out, 1, w->nb[2], k * w->nb[2]);
                ggml_tensor * xk = ggml_view_2d(ctx(), xp, out, t, xp->nb[1], k * dilation * xp->nb[1]);
                ggml_tensor * yk = ggml_mul(ctx(), xk, wk);
                y = y ? ggml_add(ctx(), y, yk) : yk;
            }
        } else if (k_width == 1) {
            y = mul_mat(ctx(), ggml_reshape_2d(ctx(), w, in, out), x);
        } else {
            const int64_t p = (k_width - 1) * dilation / 2;
            ggml_tensor * xp = pad(x, p, p);
            for (int64_t k = 0; k < k_width; k++) {
                ggml_tensor * wk = ggml_view_2d(ctx(), w, in, out, w->nb[1], k * w->nb[2]);
                ggml_tensor * xk = ggml_view_2d(ctx(), xp, in, t, xp->nb[1], k * dilation * xp->nb[1]);
                ggml_tensor * yk = mul_mat(ctx(), wk, xk);
                y = y ? ggml_add(ctx(), y, yk) : yk;
            }
        }
        return ggml_add(ctx(), y, m.tensor(name + ".bias"));
    }

    /** A convolution of width 2s and stride s padded by s / 2 on each side, its taps stored in halves. */
    ggml_tensor * down(ggml_tensor * x, const std::string & name, int stride) {
        const int64_t c = x->ne[0], t = x->ne[1], n = t / stride;
        ggml_tensor * frames = ggml_reshape_2d(ctx(), pad(x, stride / 2, stride / 2), c * stride, n + 1);
        ggml_tensor * first = ggml_view_2d(ctx(), frames, c * stride, n, frames->nb[1], 0);
        ggml_tensor * second = ggml_view_2d(ctx(), frames, c * stride, n, frames->nb[1], frames->nb[1]);
        ggml_tensor * y = ggml_add(ctx(), mul_mat(ctx(), m.tensor(name + ".first"), first),
                                   mul_mat(ctx(), m.tensor(name + ".second"), second));
        return ggml_add(ctx(), y, m.tensor(name + ".bias"));
    }

    /** The transposed convolution of width 2s, stride s and padding s / 2; weight ne = [in, out, 2s]. */
    ggml_tensor * up(ggml_tensor * x, const std::string & name, int stride) {
        ggml_tensor * w = m.tensor(name + ".weight");
        const int64_t in = w->ne[0], out = w->ne[1], k_width = w->ne[2], frames = x->ne[1], half = stride / 2;
        ggml_tensor * z = ggml_reshape_3d(ctx(), mul_mat(ctx(), ggml_reshape_2d(ctx(), w, in, out * k_width), x), out, k_width, frames);
        auto taps = [&](int64_t first_tap, int64_t taps_n, int64_t first_frame, int64_t frames_n) {
            return ggml_cont(ctx(), ggml_view_3d(ctx(), z, out, taps_n, frames_n, z->nb[1], z->nb[2],
                                                 first_tap * z->nb[1] + first_frame * z->nb[2]));
        };
        ggml_tensor * own = taps(half, stride, 0, frames);
        ggml_tensor * edge = ggml_reshape_3d(ctx(), g.zeros(out, half), out, half, 1);
        ggml_tensor * before = ggml_concat(ctx(), edge, taps(stride + half, half, 0, frames - 1), 2);
        ggml_tensor * after = ggml_concat(ctx(), taps(0, half, 1, frames - 1), edge, 2);
        ggml_tensor * y = ggml_add(ctx(), own, ggml_concat(ctx(), before, after, 1));
        return ggml_add(ctx(), ggml_reshape_2d(ctx(), y, out, stride * frames), m.tensor(name + ".bias"));
    }

    /**
     * Snake: x + sin(alpha x)^2 / (alpha + 1e-9). Metal and Vulkan run these five operations as one kernel only in
     * this order and form, x times alpha first and x added last, with alpha and inv_alpha of [channels] and x
     * contiguous; any other way of writing them takes five kernels, each a pass over the activations.
     */
    ggml_tensor * snake(ggml_tensor * x, const std::string & name) {
        ggml_tensor * s = ggml_sin(ctx(), ggml_mul(ctx(), x, m.tensor(name + ".alpha")));
        return ggml_add(ctx(), x, ggml_mul(ctx(), ggml_sqr(ctx(), s), m.tensor(name + ".inv_alpha")));
    }

    /** A residual unit: Snake, a width-7 convolution, Snake, a width-1 convolution, and the skip. */
    ggml_tensor * residual(ggml_tensor * x, const std::string & name, int dilation) {
        ggml_tensor * h = conv(snake(x, name + ".snake1"), name + ".conv1", dilation);
        h = conv(snake(h, name + ".snake2"), name + ".conv2");
        return ggml_add(ctx(), x, h);
    }
};

/**
 * The frames of the latent on either side of a frame that the decoder's samples of that frame depend on. From the last
 * layer to the first, it counts the samples beyond the frame's own that a layer's output depends on: a convolution of
 * width k and dilation d adds (k - 1) d / 2, and a transposed convolution of stride s, which gives the first half of an
 * output frame from its input frame and the one before and the second half from it and the one after, turns r samples
 * beyond its output's into ceil((r + s / 2) / s) beyond its input's.
 */
int decoder_reach(const ModelFile & m, const std::vector<int32_t> & rates) {
    int64_t reach = 0;
    auto conv = [&](const std::string & name, int64_t dilation) { reach += (m.width(name + ".weight", 2) - 1) * dilation / 2; };
    conv("codec.dec.conv_out", 1);
    for (size_t i = rates.size(); i-- > 0;) {
        const std::string b = "codec.dec.blk." + std::to_string(i);
        for (int j = 0, dilation = 1; j < kCodecResidualUnits; j++, dilation *= 3) {
            conv(b + ".res." + std::to_string(j) + ".conv1", dilation);
            conv(b + ".res." + std::to_string(j) + ".conv2", 1);
        }
        reach = (reach + rates[i] / 2 + rates[i] - 1) / rates[i];
    }
    conv("codec.dec.conv_in", 1);
    conv("codec.dec.in_proj", 1);
    return (int) reach;
}

/**
 * The fewest frames a window of the decoder decodes, its margins included. The products before the first upsampling
 * have a column for each frame of the window, and ggml v0.27.0 multiplies by 16 columns or fewer on Metal with its
 * few-row kernels, whose float sums run in another order than kernel_mul_mm's: on an Apple M5 with the F32 files
 * (2026-10-19), with the tensor API and without, every window that decoded 16 frames or fewer gave other samples than
 * decoding at once.
 */
constexpr int64_t kDecoderLeastFrames = 17;

}  // namespace

Codec::Codec(const ModelFile & m, ggml_backend_t backend) : backend_(backend), m_(m) {
    sample_rate_ = (int) m.u32("speech.sample_rate");
    hop_ = (int) m.u32("irodori-tts.codec.hop_length");
    latent_dim_ = (int) m.u32("irodori-tts.latent_dim");
    encoder_rates_ = m.i32_array("irodori-tts.codec.encoder_rates");
    decoder_rates_ = m.i32_array("irodori-tts.codec.decoder_rates");
    sha256_ = m.str("irodori-tts.codec.sha256");
    external_ = NpuPipe::open(sha256_);
    decoder_margin_ = decoder_reach(m, decoder_rates_);
    allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
}

Codec::~Codec() {
    if (allocr_) ggml_gallocr_free(allocr_);
}

ggml_tensor * Codec::build_encoder(Graph & g, const std::vector<float> & samples) const {
    Convolutions l{g, m_};
    const int64_t n = (int64_t) samples.size();
    if (n % hop_ != 0) throw std::runtime_error("the encoder takes a whole number of frames");
    ggml_tensor * x = l.conv(g.input(samples, 1, n), "codec.enc.conv_in");
    for (size_t i = 0; i < encoder_rates_.size(); i++) {
        const std::string b = "codec.enc.blk." + std::to_string(i);
        for (int j = 0, dilation = 1; j < kCodecResidualUnits; j++, dilation *= 3) x = l.residual(x, b + ".res." + std::to_string(j), dilation);
        x = l.down(l.snake(x, b + ".snake"), b + ".down", encoder_rates_[i]);
    }
    x = l.conv(l.snake(x, "codec.enc.snake"), "codec.enc.conv_out");
    return ggml_add(g.ctx(), mul_mat(g.ctx(), m_.tensor("codec.bottleneck.mean.weight"), x), m_.tensor("codec.bottleneck.mean.bias"));
}

std::vector<float> Codec::encode(const std::vector<float> & audio, int window) {
    const int64_t length = (int64_t) audio.size();
    const int64_t remainder = length % hop_;
    std::vector<float> padded = audio;
    if (remainder) {
        // torch's reflect padding, which repeats the samples before the last one in reverse.
        if (hop_ - remainder >= length) throw Error(Fault::OutOfRange, "the reference is shorter than one frame of the codec");
        for (int64_t i = 0; i < hop_ - remainder; i++) padded.push_back(audio[length - 2 - i]);
    }
    const int64_t frames = (int64_t) padded.size() / hop_;
    std::vector<float> latent((size_t) (frames * latent_dim_));
    for (int64_t a = 0; a < frames; a += window) {
        const int64_t b = std::min(frames, a + window);
        const int64_t from = std::max<int64_t>(0, a - kEncoderMargin), to = std::min(frames, b + kEncoderMargin);
        Graph g;
        ggml_tensor * out = build_encoder(g, std::vector<float>(padded.begin() + from * hop_, padded.begin() + to * hop_));
        g.output(out);
        g.compute(backend_, allocr_);
        const std::vector<float> got = Graph::read(out);
        std::copy(got.begin() + (a - from) * latent_dim_, got.begin() + (b - from) * latent_dim_, latent.begin() + a * latent_dim_);
    }
    return latent;
}

ggml_tensor * Codec::build_decoder(Graph & g, const std::vector<float> & latent, std::vector<ggml_tensor *> * stages) const {
    Convolutions l{g, m_};
    const int64_t frames = (int64_t) latent.size() / latent_dim_;
    if (frames < 2) throw std::runtime_error("the decoder takes at least two frames at once");
    ggml_tensor * x = l.conv(g.input(latent, latent_dim_, frames), "codec.dec.in_proj");
    if (stages) stages->push_back(x);
    x = l.conv(x, "codec.dec.conv_in");
    if (stages) stages->push_back(x);
    for (size_t i = 0; i < decoder_rates_.size(); i++) {
        const std::string b = "codec.dec.blk." + std::to_string(i);
        x = l.up(l.snake(x, b + ".snake"), b + ".up", decoder_rates_[i]);
        for (int j = 0, dilation = 1; j < kCodecResidualUnits; j++, dilation *= 3) x = l.residual(x, b + ".res." + std::to_string(j), dilation);
        if (stages) stages->push_back(x);
    }
    return ggml_tanh(g.ctx(), l.conv(l.snake(x, "codec.dec.out_snake"), "codec.dec.conv_out"));
}

int next_window(const WindowRule & rule, const DecodeProgress & p) {
    if (p.frames_done == 0) return (int) std::min<int64_t>(rule.first, p.frames_left);
    if (p.frames_left <= rule.floor) return (int) p.frames_left;
    const int most = (int) std::min<int64_t>(rule.ceiling, p.frames_left);
    const double buffer = p.audio_sent - p.since_first;
    const double fits = (buffer - rule.margin) / p.seconds_per_frame - 2.0 * rule.context;
    if (fits >= rule.floor) return (int) std::min<double>(most, std::floor(fits));
    const double floor_takes = p.seconds_per_frame * (rule.floor + 2.0 * rule.context);
    return floor_takes < rule.floor * rule.frame_seconds ? rule.floor : most;
}

void Codec::decode(const std::vector<float> & latent, int64_t samples, const WindowChoice & choose, const AudioSink & sink, int64_t skip) {
    using Clock = std::chrono::steady_clock;
    const int64_t frames = (int64_t) latent.size() / latent_dim_;
    const int64_t count = std::min(samples, frames * hop_);
    const AudioSink emit = [&](const float * pcm, size_t n) {
        const size_t discard = (size_t) std::min<int64_t>(skip, (int64_t) n);
        skip -= (int64_t) discard;
        return discard == n || sink(pcm + discard, n - discard);
    };
    if (external_) {
        if (count <= skip) return;
        if (const char * batch = std::getenv("IRODORI_CODEC_BATCH"); batch && std::string(batch) == "1") {
            const auto audio = external_->decode(latent, static_cast<size_t>(count));
            emit(audio.data(), audio.size());
            return;
        }
        // The first two windows keep startup work and the first playback deadline small.
        // Continuations begin at the first audible frame and carry only the codec's left context.
        const int64_t context = std::max(8, decoder_margin_);
        const int64_t needed = (count + hop_ - 1) / hop_;
        const char * first = std::getenv("IRODORI_CODEC_FIRST_FRAMES");
        const bool short_first = first && std::string(first) == "6";
        // Keep the ordinary 8-frame decode boundary so the following windows see the same latent context.
        const std::string split = first ? first : "";
        const int64_t preview = split == "6+2" ? 6 : split == "7+1" ? 7 : 0;
        const bool split_first = preview > 0 && skip == 0 &&
                                 count >= 8 * hop_ && frames >= preview + context;
        const char * sample_prefix = std::getenv("IRODORI_EXPERIMENT_CODEC_SHORT_SAMPLES");
        // These DACVAE prefixes end on decoder packet boundaries.
        const std::string sample_size = sample_prefix ? sample_prefix : "";
        const int64_t short_prefix = sample_size == "12032" ? 12032 :
                                     sample_size == "12544" ? 12544 :
                                     sample_size == "13056" ? 13056 : 0;
        const bool split_samples = preview == 7 && 6 * hop_ < short_prefix && short_prefix < 7 * hop_;
        const size_t first_prefix = split_first ? (split_samples ? short_prefix : preview * hop_) : 0;
        if (first_prefix) {
            const std::vector<float> input(latent.begin(), latent.begin() + (preview + context) * latent_dim_);
            const auto audio = external_->decode(input, first_prefix);
            if (!sink(audio.data(), audio.size())) return;
        }
        int64_t sent = skip;
        for (int window = 0; sent < count; ++window) {
            const int64_t first = sent / hop_;
            const int64_t limit = window == 0 ? (short_first && skip == 0 ? 6 : 8) : window == 1 ? 12 : 48;
            const int64_t end = std::min(needed, first + limit);
            const int64_t from = std::max<int64_t>(0, first - context);
            const int64_t to = std::min(frames, end + context);
            const std::vector<float> input(latent.begin() + from * latent_dim_, latent.begin() + to * latent_dim_);
            const int64_t offset = sent - from * hop_;
            const size_t n = static_cast<size_t>(std::min(count, end * hop_) - sent);
            const auto audio = external_->decode(input, static_cast<size_t>(offset) + n);
            const size_t delivered = window == 0 ? first_prefix : 0;
            if (!sink(audio.data() + offset + delivered, n - delivered)) return;
            sent += n;
        }
        return;
    }
    const int64_t needed = std::min(frames, (samples + hop_ - 1) / hop_);
    int64_t emitted = 0;
    DecodeProgress progress;
    Clock::time_point first_sent;
    for (int64_t a = 0; a < needed;) {
        progress.frames_done = a;
        progress.frames_left = needed - a;
        if (a > 0) progress.since_first = std::chrono::duration<double>(Clock::now() - first_sent).count();
        const int window = choose(progress);
        if (window < 1 || window > progress.frames_left) {
            throw std::logic_error("a window of " + std::to_string(window) + " frames with " + std::to_string(progress.frames_left) + " left");
        }
        const int64_t b = a + window;
        // The margin, then frames past it up to the fewest a window decodes, after the window or, where the latent
        // ends, before it.
        int64_t from = std::max<int64_t>(0, a - decoder_margin_), to = std::min(frames, b + decoder_margin_);
        if (to - from < kDecoderLeastFrames) {
            to = std::min(frames, from + kDecoderLeastFrames);
            from = std::max<int64_t>(0, to - kDecoderLeastFrames);
        }
        const Clock::time_point start = Clock::now();
        Graph g;
        ggml_tensor * out = build_decoder(g, std::vector<float>(latent.begin() + from * latent_dim_, latent.begin() + to * latent_dim_));
        g.output(out);
        g.compute(backend_, allocr_);
        const std::vector<float> audio = Graph::read(out);
        const double took = std::chrono::duration<double>(Clock::now() - start).count();
        progress.seconds_per_frame = next_estimate(progress.seconds_per_frame, took / (double) (to - from));
        const int64_t first = (a - from) * hop_, count = std::min((b - a) * hop_, samples - emitted);
        emitted += count;
        if (a == 0) first_sent = Clock::now();
        progress.audio_sent += (double) count / sample_rate_;
        if (!emit(audio.data() + first, (size_t) count)) return;
        a = b;
    }
}

}  // namespace irodori

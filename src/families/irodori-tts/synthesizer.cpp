#include "synthesizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

#include "error.h"
#include "layout.h"
#include "loudness.h"
#include "npu-pipe.h"
#include "resample.h"
#include "text-cuts.h"
#include "text-normalizer.h"
#include "wav.h"

namespace irodori {

namespace {

/** Adds the seconds from its construction to its destruction to `total`. */
struct Timer {
    double & total;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~Timer() { total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
};

}  // namespace

TailCut::TailCut(const ModelFile & m)
    : window((int) m.u32("irodori-tts.tail.window")),
      std_threshold(m.f32("irodori-tts.tail.std_threshold")),
      mean_threshold(m.f32("irodori-tts.tail.mean_threshold")) {}

void TailCut::check(const TailCut & asked) const {
    if (!asked.keep) return;
    const char * idle = asked.window != window                 ? "tail_window_size"
                        : asked.std_threshold != std_threshold   ? "tail_std_threshold"
                        : asked.mean_threshold != mean_threshold ? "tail_mean_threshold"
                                                                 : nullptr;
    if (idle) throw Error(Fault::InvalidArgument, std::string("keep_tail leaves the tail uncut, so ") + idle + " has no effect; leave out one of them", idle);
}

int TailCut::flattening_point(const std::vector<float> & latent, int frames, int latent_dim) const {
    for (int i = 0; i < frames; i++) {
        double sum = 0, squares = 0;
        for (int f = i; f < i + window; f++) {
            for (int d = 0; d < latent_dim; d++) {
                const double v = f < frames ? latent[(size_t) f * latent_dim + d] : 0.0;
                sum += v;
                squares += v * v;
            }
        }
        const double n = (double) window * latent_dim, mean = sum / n;
        const double deviation = std::sqrt(std::max(0.0, squares / n - mean * mean));
        if (deviation < std_threshold && std::fabs(mean) < mean_threshold) return i;
    }
    return frames;
}

/*
 * The decoder's windows after the first run from 24 to 48 frames, sized as it measures its speed so that the next one
 * arrives while the listener still has 0.1 s of the audio sent, a fifth of the first window, for the error of an
 * estimate made from a window or two and the time the caller takes to queue the audio. On an Apple M5 (2026-10-07,
 * 0.7.1 through the worker on speech-bench's 20 sentences) the 48-frame second window came 0.288 s after the first
 * window's 0.48 s, and on an RTX 2080 0.32 s, so a machine half as fast as the M5 ran dry between them.
 *
 * Each window decodes the frames on either side of its own that the decoder's receptive field reaches, 8 for
 * Semantic-DACVAE-Japanese-32dim: 12 frames decode 28, 24 decode 40 and 48 decode 64. A floor of 24 halves the wait for
 * a window against 48 for 25% more decoding per second of audio, where 12 would cost 75% more, which a machine that
 * decodes 48-frame windows barely faster than real time could not afford. The ceiling is 48, 0.7.1's window, so that a
 * cancel and the silence between a worker's chunks never wait longer than they did.
 *
 * The sizes may follow the clock because the audio does not depend on them: the decoder is convolutions without a
 * cache, and the margin covers its receptive field, so decoding in windows of any sizes gives the samples of decoding
 * at once, bit for bit on the CPU and on Metal (irodori-codec-check), and a seed repeats its samples. Qwen3-TTS's
 * chunked codec differs by up to 7e-4 between chunkings and keeps a fixed schedule.
 */
WindowRule Synthesizer::window_rule(int hop, int sample_rate, int margin) {
    return {12, 24, 48, margin, (double) hop / sample_rate, 0.1};
}

struct Synthesizer::PlainGraph {
    Graph graph{4096};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator;
    ggml_tensor * tokens = nullptr;
    ggml_tensor * condition = nullptr;
    DurationGraph duration;

    explicit PlainGraph(ggml_backend_t backend)
        : allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free) {}
};

Synthesizer::Synthesizer(const std::string & model_path, ggml_backend_t backend, std::optional<Attention> attention)
    : backend_(backend),
      model_(std::make_unique<ModelFile>(model_path, backend, model_layout)),
      codec_(*model_, backend),
      tokenizer_(*model_),
      text_(*model_, [&] {
          const char * setting = std::getenv("IRODORI_EXPERIMENT_TEXT_GELU_Q8");
          return setting && setting[0] == '1' && setting[1] == '\0'
              && ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
      }()),
      normalizer_(normalizer_named(model_->str("irodori-tts.text.normalizer"))),
      speaker_(*model_, "speaker"),
      duration_(*model_),
      dit_(*model_, backend, attention),
      sampler_(dit_, *model_, backend),
      reference_(*model_),
      tail_(*model_) {
    const char * text_model = std::getenv("IRODORI_TEXT_NPU_MODEL");
    const char * text_limit = std::getenv("IRODORI_TEXT_NPU_TOKENS");
    if (text_model && *text_model && text_limit && text_.dim() == 512) {
        std::error_code error;
        if (std::filesystem::equivalent(model_path, text_model, error)) {
            text_npu_max_tokens_ = std::strtoul(text_limit, nullptr, 10);
            if (const char * exact = std::getenv("IRODORI_TEXT_NPU_EXACT_TOKENS")) {
                char * end = nullptr;
                text_npu_exact_tokens_ = std::strtoul(exact, &end, 10);
                if (end == exact || *end || !text_npu_exact_tokens_ || text_npu_exact_tokens_ > text_npu_max_tokens_)
                    throw std::invalid_argument("IRODORI_TEXT_NPU_EXACT_TOKENS must be within the text offload capacity");
            }
            text_npu_ = NpuPipe::open(codec_.sha256());
            const char * duration = std::getenv("IRODORI_NPU_DURATION");
            npu_duration_ = duration && std::string(duration) == "1";
        }
    }
    if (has_prefix()) prefix_.emplace(*model_, "prefix");
    allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    const bool cpu_meanflow = dit_.meanflow() &&
        ggml_backend_dev_type(ggml_backend_get_device(backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    const char * duration_reuse = std::getenv("IRODORI_EXPERIMENT_CONTINUOUS_DURATION_REUSE");
    reuse_past_duration_ = cpu_meanflow && duration_reuse && std::string(duration_reuse) == "1";
    const char * graph_cache = std::getenv("IRODORI_EXPERIMENT_TEXT_GRAPH_CACHE");
    if (graph_cache && std::string(graph_cache) == "1" && text_.has_reusable_ids() && cpu_meanflow) {
        prepare_graph_shapes();
    }
}

void Synthesizer::prepare_graph_shapes() {
    const size_t upper = std::min(prepared_shape_limit_, static_cast<size_t>(text_.max_tokens()));
    for (size_t count = 3; count <= upper; ++count) {
        // Only tensor shapes and allocations are prepared. Every request supplies its own token IDs.
        const std::vector<int32_t> placeholder(count, 0);
        auto entry = std::make_unique<PlainGraph>(backend_);
        entry->condition = text_.build(entry->graph, placeholder, Condition::Text, nullptr, &entry->tokens);
        entry->graph.output(entry->condition);
        entry->duration = duration_.build(entry->graph, entry->condition, placeholder, model_->tensor("duration.null_speaker"));
        if (entry->duration.layout.units.empty() &&
            ggml_gallocr_alloc_graph(entry->allocator.get(), entry->graph.cgraph())) {
            plain_graphs_[count] = std::move(entry);
        }
    }
}

Synthesizer::~Synthesizer() {
    if (allocr_) ggml_gallocr_free(allocr_);
}

Voice Synthesizer::voice_from_latent(std::vector<float> latent) {
    Voice v;
    v.frames = (int) (latent.size() / codec_.latent_dim());
    v.latent = std::move(latent);
    Graph g;
    ggml_tensor * state = LatentEncoder::with_summary(g, speaker_.build(g, v.latent));
    g.output(state);
    g.compute(backend_, allocr_);
    v.speaker = Graph::read(state);
    v.speaker_tokens = (int) state->ne[1];
    return v;
}

bool Synthesizer::prepare_voice(const Voice & voice) {
    return voice.speaker_tokens > 0 && voice.speaker.size() == static_cast<size_t>(voice.speaker_tokens) * speaker_.dim()
        && sampler_.prepare_speaker(voice.speaker);
}

Voice Synthesizer::load_voice(const std::string & path) {
    if (starts_with_riff(path)) {
        return voice_from_latent(encode_reference(codec_, path, reference_).latent);
    }
    const ModelFile file(path, backend_, voice_layout(*model_));
    const bool embedding = file.str("irodori-tts-voice.source") == "embedding";
    ggml_tensor * t = file.tensor(embedding ? "speaker" : "latent");
    std::vector<float> values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    if (!embedding) return voice_from_latent(std::move(values));
    // The runtime attends to an embedding as it is, in place of the speaker condition a reference would give.
    Voice v;
    v.speaker_tokens = (int) t->ne[1];
    v.speaker = std::move(values);
    return v;
}

std::vector<float> Synthesizer::encode_history(std::vector<float> samples, int sample_rate) {
    if (!has_prefix()) throw std::logic_error("a continuation reached a file without the prefix encoder");
    const Resampler resample(sample_rate, codec_.sample_rate());
    const std::vector<float> audio = normalize_loudness(resample(std::move(samples)), codec_.sample_rate(), model_->f32("irodori-tts.prefix.lufs"));
    return codec_.encode(audio);
}

std::vector<int32_t> Synthesizer::tokens(const std::string & text, int most, const std::string & what, const char * option) const {
    std::vector<int32_t> ids = tokenizer_.encode(text);
    if ((int) ids.size() > most) {
        throw Error(Fault::OutOfRange, what + " is " + std::to_string(ids.size()) + " tokens long and Irodori-TTS takes at most " +
                                           std::to_string(most) + "; shorten it",
                    option);
    }
    return ids;
}

namespace {

/** Whether an annotation of `text` between `begin` and `end` is left open: a [...] or <...>, or a scope's tag. */
bool unclosed(const std::string & text, size_t begin, size_t end) {
    int depth = 0;
    for (size_t at = begin; at < end; at++) {
        const char c = text[at];
        if (c != '[' && c != '<') continue;
        const size_t close = text.find(c == '[' ? ']' : '>', at + 1);
        if (close == std::string::npos || close >= end) return true;
        if (c == '<') depth += text[at + 1] == '/' ? -1 : 1;
        at = close;
    }
    return depth > 0;
}

/**
 * The sentences of `text` (cut_spans()), joined where a cut would fall inside an annotation, such as a scope
 * <whisper>...</whisper>, which a piece of a chained request holds whole.
 */
std::vector<TextSpan> sentences(const std::string & text) {
    std::vector<TextSpan> out;
    for (const TextSpan & s : cut_spans(text, Cut::Sentences)) {
        if (!out.empty() && unclosed(text, out.back().begin, out.back().end)) out.back().end = s.end;
        else out.push_back(s);
    }
    return out;
}

}  // namespace

Synthesizer::Checked Synthesizer::check(const Request & r, const Voice & voice) const {
    if (r.guidance && dit_.meanflow()) throw std::logic_error("a MeanFlow model takes no guidance, and the options of its file offer none");
    Checked k;
    k.reference = voice.speaker_tokens > 0;
    if (!k.reference && !has_null_speaker()) throw std::logic_error("a voice without a reference reached a file without the null speaker");
    // v4's caption is the request's instructions; v5's is its voice caption, and its style the instructions.
    const bool v5 = has_style();
    k.caption_option = v5 ? "voice_caption" : "instructions";
    k.caption = caption_text(r.caption, normalizer_, v5 && has_caption() ? model_->str("irodori-tts.caption.prefix") : "", k.caption_option);
    if (!k.caption.empty() && !has_caption()) throw std::logic_error("a caption reached a file without the caption's encoder");
    if (!k.caption.empty() && v5 && k.reference) {
        throw Error(Fault::InvalidArgument, "a voice caption describes the voice of a request without a reference; give voice none or leave out voice_caption",
                    "voice_caption");
    }
    if (!r.style.empty() && !v5) throw std::logic_error("a style caption reached a file without the style's encoder");
    k.style = v5 ? caption_text(r.style, normalizer_, model_->str("irodori-tts.style.prefix"), "instructions") : "";
    const bool continuation = !r.history.empty();
    if (continuation && !has_prefix()) throw std::logic_error("a continuation reached a file without the prefix encoder");
    if (continuation != !normalize_text(r.original_text, normalizer_).empty()) {
        throw Error(Fault::InvalidArgument,
                    continuation ? "a continuation takes the text of the audio it follows; give original_text"
                                 : "original_text is the text of the audio a continuation follows; give that audio as well, or leave it out",
                    "original_text");
    }
    k.tail = r.tail ? *r.tail : tail_;
    k.steps = r.steps > 0 ? r.steps : sampler_.default_steps();
    duration_.check(r.length, continuation);
    // The tags' branch reads the text the model is conditioned on, a continuation's original text included.
    const bool tags = !dit_.meanflow() && model_->boolean("irodori-tts.text.tags") &&
                      strip_tags(continuation ? join_texts(r.original_text, r.text, normalizer_) : normalize_text(r.text, normalizer_)).has_value();
    k.guidance = sampler_.check(r.guidance ? *r.guidance : sampler_.guidance(), k.steps, {k.reference, !k.caption.empty(), !k.style.empty(), tags});
    tail_.check(k.tail);
    return k;
}

Synthesizer::Prepared Synthesizer::prepare(const Checked & k, const Voice & voice, const std::string & original, const std::string & text,
                                           bool predict) {
    const bool continuation = !original.empty();
    Prepared p;
    Conditions & c = p.c;
    c.speaker = voice.speaker;
    c.speaker_tokens = voice.speaker_tokens;
    const std::string normalized = normalize_text(text, normalizer_);
    if (normalized.empty()) throw Error(Fault::InvalidArgument, "the text is empty after normalization; give a text to speak", "text");
    const int most = text_.max_tokens();
    // A continuation's model reads the original text and the text joined.
    std::vector<int32_t> ids = tokens(normalized, most, "the text", "text");
    if (continuation) ids = tokens(join_texts(original, text, normalizer_), most, "the original text and the text together", "original_text");
    c.text_tokens = (int) ids.size();
    // The text without its tags, for the branch of the guidance that leaves them out.
    std::vector<int32_t> untagged_ids;
    if (!dit_.meanflow() && model_->boolean("irodori-tts.text.tags") && Sampler::tags_guided(k.guidance)) {
        const std::optional<std::string> untagged = strip_tags(continuation ? join_texts(original, text, normalizer_) : normalized);
        if (untagged) untagged_ids = tokens(*untagged, most, "the text without its tags", "text");
    }
    // A caption is tokenized as it is, after <s>, as the runtime's caption tokenizer takes it.
    const std::vector<int32_t> caption_ids =
        k.caption.empty() ? std::vector<int32_t>() : tokens(k.caption, (int) model_->u32("irodori-tts.caption.max_tokens"), "the caption", k.caption_option);
    const std::vector<int32_t> style_ids =
        k.style.empty() ? std::vector<int32_t>() : tokens(k.style, (int) model_->u32("irodori-tts.style.max_tokens"), "the style caption", "instructions");
    bool external_text = text_npu_ && ids.size() <= text_npu_max_tokens_ &&
                               (!text_npu_exact_tokens_ || (!continuation && ids.size() == text_npu_exact_tokens_));
    bool external_duration = external_text && npu_duration_ && predict && !continuation &&
                             !k.reference && caption_ids.empty() && style_ids.empty();
    if (external_duration) {
        const auto layout = duration_.layout(ids);
        external_duration = std::none_of(layout.silent.begin(), layout.silent.end(), [](bool silent) { return silent; });
    }
    if (external_duration && untagged_ids.empty()) {
        c.text = text_npu_->encode_text(ids, text_.dim(), &p.predicted);
        return p;
    }
    if (text_npu_exact_tokens_) external_text = false;
    const bool remember_duration = reuse_past_duration_ && !external_text && !external_duration &&
        !k.reference && caption_ids.empty() && style_ids.empty();
    const auto remember = [&](float sum) {
        if (remember_duration) {
            past_duration_ids_ = ids;
            past_duration_sum_ = sum;
        }
    };
    if (predict && !external_text && !continuation && !k.reference && caption_ids.empty() && style_ids.empty() &&
        untagged_ids.empty() && ids.size() < plain_graphs_.size() && plain_graphs_[ids.size()]) {
        TokenLayout layout = duration_.layout(ids);
        if (layout.units.empty()) {
            PlainGraph & entry = *plain_graphs_[ids.size()];
            entry.graph.set(entry.tokens, ids);
            entry.graph.compute_again(backend_);
            c.text = Graph::read(entry.condition);
            entry.duration.layout = std::move(layout);
            p.predicted = duration_.predicted_sum(entry.duration);
            remember(p.predicted);
            return p;
        }
    }
    Graph g;
    ggml_tensor * state = external_text
        ? g.input(text_npu_->encode_text(ids, text_.dim(), external_duration ? &p.predicted : nullptr), text_.dim(), ids.size())
        : text_.build(g, ids);
    g.output(state);
    ggml_tensor * untagged_state = untagged_ids.empty() ? nullptr : text_.build(g, untagged_ids);
    ggml_tensor * caption_state = caption_ids.empty() ? nullptr : text_.build(g, caption_ids, Condition::Caption);
    ggml_tensor * style_state = style_ids.empty() ? nullptr : text_.build(g, style_ids, Condition::Style);
    for (ggml_tensor * s : {untagged_state, caption_state, style_state}) {
        if (s) g.output(s);
    }
    std::vector<DurationGraph> durations;
    std::optional<float> prior_prediction;
    if (predict && !external_duration) {
        // The speaker's summary is its condition's first token, or the learned null speaker without a reference.
        ggml_tensor * summary = k.reference ? g.input(std::vector<float>(voice.speaker.begin(), voice.speaker.begin() + speaker_.dim()), speaker_.dim())
                                            : model_->tensor("duration.null_speaker");
        const auto run = [&](const std::vector<int32_t> & tokens, ggml_tensor * text_state) {
            durations.push_back(duration_.build(g, text_state, tokens, summary, caption_state, style_state));
            for (ggml_tensor * out : {durations.back().sum, durations.back().frames, durations.back().rates, durations.back().units}) {
                if (out) g.output(out);
            }
        };
        run(ids, state);
        if (continuation) {
            // The runtime predicts a continuation's length from its text alone, which falls short of the speech the
            // model makes of it after the audio it follows: chained a sentence at a time, each sentence ran past its
            // length and the last of a paragraph went unspoken (v5-Small, 6 paragraphs, 2 voices, 2 seeds on
            // 2026-12-08). The frames the predictor gives the two texts joined, less those of the original text
            // alone, are its length within them, and lost no sentence.
            const std::vector<int32_t> before = tokens(normalize_text(original, normalizer_), most, "the original text", "original_text");
            if (remember_duration && before == past_duration_ids_) {
                prior_prediction = past_duration_sum_;
            } else {
                run(before, text_.build(g, before));
            }
        }
    }
    g.compute(backend_, allocr_);
    c.text = Graph::read(state);
    if (untagged_state) {
        c.untagged = Graph::read(untagged_state);
        c.untagged_tokens = (int) untagged_ids.size();
    }
    if (caption_state) {
        c.caption = Graph::read(caption_state);
        c.caption_tokens = (int) caption_ids.size();
    }
    if (style_state) {
        c.style = Graph::read(style_state);
        c.style_tokens = (int) style_ids.size();
    }
    if (!durations.empty()) {
        p.predicted = duration_.predicted_sum(durations[0]);
        remember(p.predicted);
        if (prior_prediction) p.predicted -= *prior_prediction;
        else if (durations.size() > 1) p.predicted -= duration_.predicted_sum(durations[1]);
    }
    return p;
}

std::vector<Synthesizer::Piece> Synthesizer::plan(const Request & r, const Checked & k, const Voice & voice, Stats & st) {
    Timer t{st.text};
    const bool continues = !r.history.empty();
    const auto whole = [&] {
        Prepared prepared = prepare(k, voice, r.original_text, r.text, !r.length.fixed());
        Piece p{{0, r.text.size()}, std::move(prepared.c), prepared.predicted, {}};
        p.length = duration_.length(r.length, p.predicted, continues);
        return std::vector<Piece>{std::move(p)};
    };
    // A request chains its sentences where it can continue audio, a length is predicted, and no noise is given, which
    // a single pass draws from.
    if (!has_prefix() || r.length.fixed() || !r.noise.empty()) return whole();
    const std::vector<TextSpan> spans = sentences(r.text);
    if (spans.size() <= 1) return whole();
    // The model reads at most its tokens of the original text and the text together, which the last piece reads.
    tokens(continues ? join_texts(r.original_text, r.text, normalizer_) : normalize_text(r.text, normalizer_), text_.max_tokens(),
           continues ? "the original text and the text together" : "the text", continues ? "original_text" : "text");
    const auto piece = [&](size_t first, size_t end) {
        const TextSpan span{spans[first].begin, spans[end - 1].end};
        const std::string before = r.original_text + r.text.substr(0, span.begin);
        Prepared prepared = prepare(k, voice, before, r.text.substr(span.begin, span.end - span.begin), true);
        return Piece{span, std::move(prepared.c), prepared.predicted, {}};
    };
    const auto frames = [&](const Piece & p) { return duration_.scaled_frames(r.length, p.predicted); };
    // The first sentence is spoken alone, so that its audio comes as soon as one sentence's; each later piece continues
    // the audio before it, all the rest at once where its length leaves the shortest history room in the training clip,
    // and otherwise in pieces of at most half the clip, each of which then keeps at least as much history.
    std::vector<Piece> out{piece(0, 1)};
    const double half = model_->u32("irodori-tts.prefix.clip_frames") / 2.0;
    for (size_t next = 1; next < spans.size();) {
        Piece rest = piece(next, spans.size());
        size_t end = spans.size();
        if (frames(rest) > duration_.longest_frames(true)) {
            end = next + 1;
            rest = piece(next, end);
            while (end < spans.size()) {
                Piece longer = piece(next, end + 1);
                if (frames(longer) > half) break;
                rest = longer;
                end++;
            }
        }
        out.push_back(rest);
        next = end;
    }
    for (size_t i = 0; i < out.size(); i++) out[i].length = duration_.length(r.length, out[i].predicted, continues || i > 0);
    return out;
}

std::vector<float> Synthesizer::pass(const Request & r, const Checked & k, const Voice & voice, const Piece & piece,
                                     const std::vector<float> & preceding, bool first, const AudioSink & sink, Stats & st,
                                     std::chrono::steady_clock::time_point start) {
    const int latent_dim = codec_.latent_dim();
    const bool continuation = !preceding.empty();
    Conditions c = piece.c;
    const int frames = piece.length.frames;
    std::vector<float> history;
    if (continuation) {
        // The most recent history that fits the training clip with the target, as the runtime's _crop_histories() keeps it.
        Timer t{st.text};
        const int total = (int) (preceding.size() / latent_dim);
        const int recent = std::min(total, (int) model_->u32("irodori-tts.prefix.max_frames"));
        const int kept = std::min(recent, (int) model_->u32("irodori-tts.prefix.clip_frames") - frames);
        history.assign(preceding.end() - (std::ptrdiff_t) recent * latent_dim, preceding.end());
        const std::vector<float> cropped(history.end() - (std::ptrdiff_t) kept * latent_dim, history.end());
        if (kept > 0) {
            Graph g;
            ggml_tensor * state = prefix_->build(g, cropped);
            g.output(state);
            g.compute(backend_, allocr_);
            c.prefix = Graph::read(state);
            c.prefix_tokens = (int) state->ne[1];
        }
        c.prefix_patch = prefix_->patch_size();
        c.target_start = kept;
    }
    std::vector<float> x;
    {
        Timer t{st.sampling};
        const size_t n = (size_t) frames * latent_dim, m = k.guidance.speaker_noise ? voice.speaker.size() : 0;
        std::vector<float> noise = r.noise, speaker_draw = r.speaker_noise;
        if (noise.empty()) {
            // The runtime draws the speaker's noise after the latent's from the same generator.
            noise = gaussian_noise(r.seed, n + m);
            speaker_draw.assign(noise.begin() + (std::ptrdiff_t) n, noise.end());
            noise.resize(n);
        }
        if (noise.size() != n || speaker_draw.size() != m) {
            throw std::runtime_error("the given noise has " + std::to_string(noise.size() / latent_dim) + " frames and the speech " +
                                     std::to_string(frames) + ", or its speaker noise " + std::to_string(speaker_draw.size()) + " values where " +
                                     std::to_string(m) + " are wanted");
        }
        if (k.guidance.speaker_noise) c.speaker_noise = speaker_noise(speaker_draw, voice.speaker);
        // The first pass reports its progress, before any audio; a later one only asks whether to stop.
        const std::function<bool(double)> progress =
            first ? r.progress : std::function<bool(double)>([&](double) { return !(r.stopped && r.stopped()); });
        x = sampler_.sample(c, std::move(noise), frames, k.steps, k.guidance, progress);
    }
    if (x.empty()) return {};
    int64_t samples = piece.length.samples;
    if (!k.tail.keep) {
        const int flat = k.tail.flattening_point(x, frames, latent_dim);
        if (flat > 0) samples = std::min(samples, (int64_t) flat * codec_.hop());
    }
    {
        Timer t{st.codec};
        // The runtime decodes a continuation after the last second of its history, which the decoder's receptive field
        // reaches, and leaves that second out of the audio.
        const int context = continuation ? std::min((int) (history.size() / latent_dim), (int) model_->u32("irodori-tts.prefix.decode_frames")) : 0;
        std::vector<float> latent(history.end() - (std::ptrdiff_t) context * latent_dim, history.end());
        latent.insert(latent.end(), x.begin(), x.end());
        const int64_t skip = (int64_t) context * codec_.hop();
        if (r.observe_decoder_input) r.observe_decoder_input(latent, skip + samples);
        bool stopped = false;
        const WindowRule rule = window_rule(codec_.hop(), codec_.sample_rate(), codec_.decoder_margin());
        const AudioSink emit = [&](const float * s, size_t n) {
            if (st.samples == 0) st.first_audio = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            st.samples += n;
            stopped = !sink(s, n);
            return !stopped;
        };
        codec_.decode(latent, skip + samples, [&](const DecodeProgress & p) { return next_window(rule, p); }, emit, skip);
        if (stopped) return {};
    }
    st.frames += frames;
    // The frames that hold the audio kept, which a later piece continues, as the runtime's caller keeps them.
    x.resize((size_t) ((samples + codec_.hop() - 1) / codec_.hop()) * latent_dim);
    return x;
}

bool Synthesizer::fits_text(const std::string & past, const std::string & text) const {
    return tokenizer_.encode(join_texts(past, text, normalizer_)).size() <= static_cast<size_t>(text_.max_tokens());
}

size_t Synthesizer::synthesize(const Request & r, const Voice & voice, const AudioSink & sink, Stats * stats,
                              std::vector<float> * generated_latent) {
    if (generated_latent) generated_latent->clear();
    const Checked k = check(r, voice);
    Stats local;
    Stats & st = stats ? *stats : local;
    st = Stats{};
    const auto start = std::chrono::steady_clock::now();
    const std::vector<Piece> pieces = plan(r, k, voice, st);
    std::vector<float> preceding = r.history;
    bool complete = true;
    for (size_t i = 0; i < pieces.size(); i++) {
        const std::vector<float> x = pass(r, k, voice, pieces[i], preceding, i == 0, sink, st, start);
        if (x.empty()) {
            complete = false;
            break;
        }
        preceding.insert(preceding.end(), x.begin(), x.end());
    }
    if (complete && generated_latent) generated_latent->assign(preceding.begin() + r.history.size(), preceding.end());
    st.tokens = (int) tokenizer_.encode(normalize_text(r.text, normalizer_)).size();
    return st.samples;
}

}  // namespace irodori

// Times Irodori-TTS's stages on each text given, in the voice of a reference WAVE file, of a voice file or of none,
// from seed 1 with the model's steps: the voice's encoding once, then for each text the median over the runs of the
// whole synthesis, its time to first audio, the text and the condition (the text encoder, the caption's where there is
// one, and the duration predictor), the DiT's sampling, the codec's decoding, and its first window, the time from the
// end of the sampling to the first audio, and the RTFx, the seconds of audio over the median synthesis's. One
// synthesis of the first text goes first, untimed, so that the times leave out the compilation of a GPU's kernels. It
// prints one JSON object per line. IRODORI_TIMING_GGML_THREADS overrides the backend thread count.
//
// usage: irodori-tts-timing <model.gguf> <gpu|cpu|device name> <runs> <reference.wav|voice file|none> <text>...

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "irodori-tts/synthesizer.h"
#include "json.h"

using namespace irodori;

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 6) {
        std::fprintf(stderr, "usage: %s <model.gguf> <gpu|cpu|device name> <runs> <reference.wav|voice file|none> <text>...\n", args[0].c_str());
        return 2;
    }
    try {
        const int runs = std::stoi(args[3]);
        if (runs < 1) throw std::runtime_error("runs must be positive");
        int threads = default_threads();
        if (const char * value = std::getenv("IRODORI_TIMING_GGML_THREADS")) {
            size_t parsed = 0;
            threads = std::stoi(value, &parsed);
            if (value[parsed] != '\0' || threads < 1) throw std::runtime_error("IRODORI_TIMING_GGML_THREADS must be a positive integer");
        }
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(start_device(find_device(args[2]), threads), ggml_backend_free);
        Synthesizer synth(args[1], backend.get());
        const auto start = Clock::now();
        const Voice voice = args[4] == "none" ? Voice{} : synth.load_voice(args[4]);
        std::printf("{\"voice\":%s,\"device\":%s,\"attention\":%s,\"encoding\":%.3f,\"ggml_threads\":%d}\n", json_string(args[4]).c_str(),
                    json_string(ggml_backend_name(backend.get())).c_str(), json_string(attention_name(synth.attention())).c_str(),
                    std::chrono::duration<double>(Clock::now() - start).count(), threads);
        Request request;
        request.seed = 1;
        if (const char * value = std::getenv("IRODORI_TIMING_STEPS")) {
            size_t parsed = 0;
            request.steps = std::stoi(value, &parsed);
            if (value[parsed] != '\0' || request.steps < 1) throw std::runtime_error("IRODORI_TIMING_STEPS must be a positive integer");
        }
        if (const char * value = std::getenv("IRODORI_TIMING_DURATION")) {
            size_t parsed = 0;
            request.length.seconds = std::stod(value, &parsed);
            if (value[parsed] != '\0' || !std::isfinite(request.length.seconds) || request.length.seconds <= 0) {
                throw std::runtime_error("IRODORI_TIMING_DURATION must be positive seconds");
            }
        }
        std::optional<size_t> marked_sample;
        if (const char * value = std::getenv("IRODORI_TIMING_SAMPLE_MARK")) {
            size_t parsed = 0;
            const auto sample = std::stoll(value, &parsed);
            if (value[parsed] != '\0' || sample < 0) throw std::runtime_error("IRODORI_TIMING_SAMPLE_MARK must be a nonnegative sample index");
            marked_sample = static_cast<size_t>(sample);
        }
        std::vector<float> expected_pcm;
        if (const char * reference = std::getenv("IRODORI_TIMING_VERIFY_PCM")) {
            if (args.size() != 6) throw std::runtime_error("PCM verification requires exactly one text");
            std::ifstream input(reference, std::ios::binary | std::ios::ate);
            const auto size = input.tellg();
            if (size <= 0 || size % sizeof(float) != 0) throw std::runtime_error("invalid PCM reference size");
            expected_pcm.resize(static_cast<size_t>(size) / sizeof(float));
            input.seekg(0);
            if (!input.read(reinterpret_cast<char *>(expected_pcm.data()), size)) {
                throw std::runtime_error("could not read PCM reference");
            }
        }
        auto verify_pcm = [&](const float * data, size_t count, size_t offset) {
            if (expected_pcm.empty()) return;
            if (offset > expected_pcm.size() || count > expected_pcm.size() - offset ||
                std::memcmp(data, expected_pcm.data() + offset, count * sizeof(float)) != 0) {
                throw std::runtime_error("PCM differs from the reference in the callback starting at sample " +
                                         std::to_string(offset));
            }
        };
        auto verify_length = [&](size_t count) {
            if (!expected_pcm.empty() && count != expected_pcm.size()) {
                throw std::runtime_error("PCM reference and synthesized length differ");
            }
        };
        request.text = args[5];
        size_t initial_samples = 0;
        const auto warmup = [&](const float * samples, size_t count) {
            verify_pcm(samples, count, initial_samples);
            initial_samples += count;
            return true;
        };
        if (const char * base = std::getenv("IRODORI_CAPTURE_CODEC")) {
            if (args.size() != 6) throw std::runtime_error("IRODORI_CAPTURE_CODEC requires exactly one text");
            std::ofstream latent(std::string(base) + ".latent.f32", std::ios::binary);
            std::ofstream pcm(std::string(base) + ".pcm.f32", std::ios::binary);
            latent.exceptions(std::ios::failbit | std::ios::badbit);
            pcm.exceptions(std::ios::failbit | std::ios::badbit);
            bool captured = false;
            request.observe_decoder_input = [&](const std::vector<float> & input, int64_t) {
                if (captured) throw std::runtime_error("codec capture requires a single synthesis pass");
                latent.write(reinterpret_cast<const char *>(input.data()), input.size() * sizeof(float));
                captured = true;
            };
            synth.synthesize(request, voice, [&](const float * samples, size_t count) {
                pcm.write(reinterpret_cast<const char *>(samples), count * sizeof(float));
                return warmup(samples, count);
            });
            request.observe_decoder_input = {};
        } else {
            synth.synthesize(request, voice, warmup);
        }
        verify_length(initial_samples);
        for (size_t a = 5; a < args.size(); a++) {
            request.text = args[a];
            std::vector<double> total, first_audio, text, sampling, codec, first_window;
            std::vector<double> first_text, first_sampling, first_chunk, min_slack, mark_delivery;
            size_t chunks = 0;
            Stats stats;
            for (int r = 0; r < runs; r++) {
                stats = Stats{};
                const auto begin = Clock::now();
                size_t sent = 0;
                double first_callback = 0.0;
                double slack = 0.0;
                chunks = 0;
                synth.synthesize(request, voice, [&](const float * samples, size_t count) {
                    const double arrived = std::chrono::duration<double>(Clock::now() - begin).count();
                    if (chunks == 0) {
                        first_callback = arrived;
                        first_text.push_back(stats.text);
                        first_sampling.push_back(stats.sampling);
                        first_chunk.push_back((double) count / synth.sample_rate());
                    } else {
                        const double remaining = first_callback + (double) sent / synth.sample_rate() - arrived;
                        slack = chunks == 1 ? remaining : std::min(slack, remaining);
                    }
                    if (marked_sample && *marked_sample >= sent && *marked_sample - sent < count) {
                        mark_delivery.push_back(arrived);
                    }
                    verify_pcm(samples, count, sent);
                    sent += count;
                    chunks++;
                    return true;
                }, &stats);
                if (chunks == 0) throw std::runtime_error("synthesis did not emit audio");
                verify_length(sent);
                if (chunks > 1) min_slack.push_back(slack);
                total.push_back(std::chrono::duration<double>(Clock::now() - begin).count());
                first_audio.push_back(first_callback);
                text.push_back(stats.text);
                sampling.push_back(stats.sampling);
                codec.push_back(stats.codec);
                first_window.push_back(stats.first_audio - first_text.back() - first_sampling.back());
            }
            const double seconds = (double) stats.samples / synth.sample_rate();
            std::printf("{\"text\":%s,\"tokens\":%d,\"frames\":%d,\"seconds\":%.2f,\"total\":%.3f,\"time_to_first_audio\":%.6f,\"text_and_condition\":%.4f,"
                        "\"sampling\":%.3f,\"codec\":%.3f,\"first_window\":%.4f,\"rtfx\":%.2f,"
                        "\"chunks\":%zu,\"first_chunk_seconds\":%.3f,\"first_text_and_condition\":%.4f,"
                        "\"first_sampling\":%.4f,\"min_playback_slack\":%s}\n",
                        json_string(request.text).c_str(), stats.tokens, stats.frames, seconds, median(total), median(first_audio),
                        median(text), median(sampling), median(codec), median(first_window), seconds / median(total),
                        chunks, median(first_chunk), median(first_text), median(first_sampling),
                        min_slack.empty() ? "null" : std::to_string(median(min_slack)).c_str());
            if (marked_sample && !mark_delivery.empty()) {
                const double scheduled = median(first_audio) + static_cast<double>(*marked_sample) / synth.sample_rate();
                std::printf("{\"pcm_sample_mark\":%zu,\"available_seconds\":%.6f,\"scheduled_playback_seconds\":%.6f}\n",
                            *marked_sample, median(mark_delivery), scheduled);
            }
            if (!expected_pcm.empty()) {
                std::printf("{\"verified_pcm_samples\":%zu,\"verified_syntheses\":%d}\n",
                            expected_pcm.size(), runs + 1);
            }
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

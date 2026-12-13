#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "irodori-tts/synthesizer.h"

int main(int argc, char ** argv) {
    using namespace irodori;
    using Clock = std::chrono::steady_clock;
    const auto args = utf8_args(argc, argv);
    if (args.size() < 2 || args.size() > 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> [voice file|none]\n", args[0].c_str());
        return 2;
    }
    try {
        const char * fused = std::getenv("IRODORI_FUSED_DIT");
        const char * cached = std::getenv("IRODORI_DIT_CACHED");
        if (fused && std::string(fused) == "1" && (!cached || std::string(cached) != "1")) {
            throw std::runtime_error("launch the NPU stream with --cached-dit to avoid compiling during speech");
        }
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(start_device(find_device("cpu"), 2), ggml_backend_free);
        Synthesizer synth(args[1], backend.get());
        if (!synth.has_prefix()) throw std::runtime_error("Continuous requires an Irodori model with a prefix encoder");
        const auto voice_start = Clock::now();
        const Voice voice = args.size() > 2 && args[2] != "none" ? synth.load_voice(args[2]) : Voice{};
        const auto voice_loaded = Clock::now();
        const char * prepare_setting = std::getenv("IRODORI_STREAM_PREPARE_VOICE");
        const bool prepare_voice = prepare_setting && std::string(prepare_setting) == "1";
        const bool prepared = prepare_voice && synth.prepare_voice(voice);
        const double voice_seconds = std::chrono::duration<double>(voice_loaded - voice_start).count();
        const double prepare_seconds = std::chrono::duration<double>(Clock::now() - voice_loaded).count();
        const auto read_steps = [](const char * name, int fallback) {
            const char * setting = std::getenv(name);
            if (!setting) return fallback;
            size_t parsed = 0;
            const int count = std::stoi(setting, &parsed);
            if (setting[parsed] != '\0' || count < 1) {
                throw std::runtime_error(std::string(name) + " must be a positive integer");
            }
            return count;
        };
        const char * trace_setting = std::getenv("IRODORI_STREAM_CALLBACK_TRACE");
        const bool trace = trace_setting && std::string(trace_setting) == "1";
        const char * phase_setting = std::getenv("IRODORI_STREAM_PHASE_TRACE");
        const bool phase_trace = phase_setting && std::string(phase_setting) == "1";
        const auto ns = [](Clock::time_point time) {
            return static_cast<long long>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count());
        };
        const int steps = read_steps("IRODORI_STREAM_STEPS", 0);
        const int continuation_steps = read_steps("IRODORI_STREAM_CONTINUATION_STEPS", steps);
        const auto discard = [](const float *, size_t) { return true; };
        Request warm;
        const char * warm_text = trace ? std::getenv("IRODORI_STREAM_TRACE_WARM_TEXT") : nullptr;
        warm.text = warm_text && *warm_text ? warm_text : "こんにちは。";
        warm.seed = 1;
        warm.steps = steps;
        synth.synthesize(warm, voice, discard);
        const char * warm_continuation = std::getenv("IRODORI_STREAM_WARM_SHORT_CONTINUATION");
        if (warm_continuation && std::string(warm_continuation) == "1") {
            Request first;
            first.text = "はい。";
            first.seed = 1;
            first.steps = steps;
            std::vector<float> history_latent;
            synth.synthesize(first, voice, discard, nullptr, &history_latent);
            if (history_latent.empty()) throw std::runtime_error("short continuation warmup produced no latent");
            Request next;
            next.text = "わかりました。";
            next.original_text = first.text;
            next.history = std::move(history_latent);
            next.seed = 1;
            next.steps = continuation_steps;
            synth.synthesize(next, voice, discard);
        }
        if (phase_trace) {
            std::fprintf(stderr, "{\"voice_prepare\":{\"tokens\":%d,\"load_seconds\":%.9f,"
                                 "\"prepare_seconds\":%.9f,\"prepared\":%s}}\n",
                         voice.speaker_tokens, voice_seconds, prepare_seconds, prepared ? "true" : "false");
        }
        std::fprintf(stderr, "{\"event\":\"ready\",\"sample_rate\":%d}\n", synth.sample_rate());

        struct Chunk {
            std::string text;
            std::vector<float> latent;
        };
        std::deque<Chunk> history;
        std::string line;
        size_t index = 0;
        while (std::getline(std::cin, line)) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) {
                history.clear();
                continue;
            }
            const auto begin = Clock::now();
            Request request;
            request.text = line;
            request.seed = 1;
            do {
                request.original_text.clear();
                for (const auto & chunk : history) request.original_text += chunk.text;
                if (synth.fits_text(request.original_text, request.text)) break;
                if (history.empty()) throw std::runtime_error("a text chunk exceeds the model's text window");
                history.pop_front();
            } while (true);
            request.steps = history.empty() ? steps : continuation_steps;
            for (const auto & chunk : history) {
                request.history.insert(request.history.end(), chunk.latent.begin(), chunk.latent.end());
            }

            size_t passes = 0;
            if (trace) request.observe_decoder_input = [&](const std::vector<float> &, int64_t) { ++passes; };
            size_t callbacks = 0;
            double ttfa = 0;
            Chunk chunk{line, {}};
            Stats stats;
            const auto call_start = Clock::now();
            const size_t samples = synth.synthesize(request, voice, [&](const float * pcm, size_t n) {
                const auto callback = Clock::now();
                if (std::fwrite(pcm, sizeof(float), n, stdout) != n || std::fflush(stdout) != 0) return false;
                const auto delivered = Clock::now();
                if (trace) {
                    std::fprintf(stderr, "{\"event\":\"pcm\",\"index\":%zu,\"callback\":%zu,\"samples\":%zu,"
                                 "\"started_ns\":%lld,\"delivered_ns\":%lld}\n", index + 1, callbacks + 1, n,
                                 ns(begin), ns(delivered));
                }
                if (callbacks++ == 0) {
                    ttfa = std::chrono::duration<double>(delivered - begin).count();
                    std::fprintf(stderr, "{\"event\":\"first_pcm\",\"index\":%zu,\"samples\":%zu,\"ttfa\":%.6f}\n",
                                 index + 1, n, ttfa);
                    if (phase_trace) {
                        std::fprintf(stderr, "{\"event\":\"first_phases\",\"index\":%zu,"
                                             "\"text_seconds\":%.9f,\"sampling_seconds\":%.9f,\"call_ttfa\":%.9f}\n",
                                     index + 1, stats.text, stats.sampling,
                                             std::chrono::duration<double>(callback - call_start).count());
                    }
                }
                return true;
            }, phase_trace ? &stats : nullptr, &chunk.latent);
            if (chunk.latent.empty()) throw std::runtime_error("the stream did not finish the text chunk");
            const double total = std::chrono::duration<double>(Clock::now() - begin).count();
            if (trace) std::fprintf(stderr, "{\"event\":\"passes\",\"index\":%zu,\"count\":%zu}\n", index + 1, passes);
            std::fprintf(stderr, "{\"event\":\"chunk\",\"index\":%zu,\"history_frames\":%zu,\"samples\":%zu,"
                                 "\"callbacks\":%zu,\"ttfa\":%.6f,\"total\":%.6f}\n",
                         ++index, request.history.size() / synth.codec().latent_dim(), samples, callbacks, ttfa, total);
            history.push_back(std::move(chunk));
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

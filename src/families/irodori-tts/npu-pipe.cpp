#include "npu-pipe.h"

#include <cstdlib>
#include <mutex>

#include "dit.h"
#include "error.h"

namespace irodori {

namespace {

std::mutex exchange;

}  // namespace

std::unique_ptr<NpuPipe> NpuPipe::open(const std::string & codec_hash) {
    const char * request = std::getenv("IRODORI_CODEC_REQUEST");
    if (!request) return {};
    const char * response = std::getenv("IRODORI_CODEC_RESPONSE");
    const char * hash = std::getenv("IRODORI_CODEC_SHA256");
    if (!response || !hash || codec_hash != hash) {
        throw Error(Fault::Device, "the external Irodori worker must provide a response pipe and the GGUF codec hash");
    }
    return std::make_unique<NpuPipe>(request, response);
}

NpuPipe::NpuPipe(const char * request, const char * response) {
    try {
        request_.exceptions(std::ios::badbit | std::ios::failbit);
        response_.exceptions(std::ios::badbit | std::ios::failbit);
        request_.open(request, std::ios::binary);
        response_.open(response, std::ios::binary);
    } catch (const std::ios_base::failure & e) {
        throw Error(Fault::Device, "cannot open the external Irodori worker pipes: " + std::string(e.what()));
    }
}

std::vector<float> NpuPipe::encode_text(const std::vector<int32_t> & ids, int width, float * duration) {
    const std::lock_guard<std::mutex> guard(exchange);
    const uint64_t op = duration ? 6 : 4;
    const uint64_t header[] = {op, ids.size()};
    std::vector<float> state(ids.size() * width);
    try {
        request_.write(reinterpret_cast<const char *>(header), sizeof(header));
        request_.write(reinterpret_cast<const char *>(ids.data()), ids.size() * sizeof(int32_t));
        request_.flush();
        response_.read(reinterpret_cast<char *>(state.data()), state.size() * sizeof(float));
        if (duration) response_.read(reinterpret_cast<char *>(duration), sizeof(*duration));
    } catch (const std::ios_base::failure & e) {
        throw Error(Fault::Device, "the external Irodori text encoder stopped: " + std::string(e.what()));
    }
    return state;
}

bool NpuPipe::prepare_speaker(const std::vector<float> & speaker) {
    const std::lock_guard<std::mutex> guard(exchange);
    const uint64_t header[] = {7, speaker.size()};
    try {
        request_.write(reinterpret_cast<const char *>(header), sizeof(header));
        request_.write(reinterpret_cast<const char *>(speaker.data()), speaker.size() * sizeof(float));
        request_.flush();
        char prepared = 0;
        response_.read(&prepared, 1);
        return prepared == 1;
    } catch (const std::ios_base::failure & e) {
        throw Error(Fault::Device, "the external Irodori speaker preparation stopped: " + std::string(e.what()));
    }
}

std::vector<float> NpuPipe::decode(const std::vector<float> & latent, size_t samples) {
    const std::lock_guard<std::mutex> guard(exchange);
    const uint64_t header[] = {0, latent.size(), samples};
    std::vector<float> audio(samples);
    try {
        request_.write(reinterpret_cast<const char *>(header), sizeof(header));
        request_.write(reinterpret_cast<const char *>(latent.data()), latent.size() * sizeof(float));
        request_.flush();
        response_.read(reinterpret_cast<char *>(audio.data()), audio.size() * sizeof(float));
    } catch (const std::ios_base::failure & e) {
        throw Error(Fault::Device, "the external Irodori decoder stopped: " + std::string(e.what()));
    }
    return audio;
}

void NpuPipe::send_latent(const Conditions & c, const std::vector<float> & latent) {
    for (const auto * tensor : {&latent, &c.text, &c.speaker, &c.style, &c.prefix}) {
        const uint64_t count = tensor->size();
        request_.write(reinterpret_cast<const char *>(&count), sizeof(count));
        if (count) request_.write(reinterpret_cast<const char *>(tensor->data()), count * sizeof(float));
    }
}

std::vector<float> NpuPipe::sample(const Conditions & c, const std::vector<float> & latent, int frames,
                                    const std::vector<float> & times) {
    const std::lock_guard<std::mutex> guard(exchange);
    const uint64_t header[] = {5, times.size()};
    const int32_t shape[] = {frames, c.target_start, c.prefix_patch};
    std::vector<float> result(latent.size());
    try {
        request_.write(reinterpret_cast<const char *>(header), sizeof(header));
        request_.write(reinterpret_cast<const char *>(shape), sizeof(shape));
        request_.write(reinterpret_cast<const char *>(times.data()), times.size() * sizeof(float));
        send_latent(c, latent);
        request_.flush();
        char available = 0;
        response_.read(&available, 1);
        if (!available) return {};
        response_.read(reinterpret_cast<char *>(result.data()), result.size() * sizeof(float));
    } catch (const std::ios_base::failure & e) {
        throw Error(Fault::Device, "the external Irodori sampler stopped: " + std::string(e.what()));
    }
    return result;
}

std::vector<float> NpuPipe::velocity(const Conditions & c, const std::vector<float> & latent, int frames, float t, float delta) {
    const std::lock_guard<std::mutex> guard(exchange);
    const char * cached = std::getenv("IRODORI_DIT_CACHED");
    const uint64_t op = cached && std::string(cached) == "1" ? 3 : 1;
    const float times[] = {t, delta};
    const int32_t shape[] = {frames, c.target_start, c.prefix_patch};
    std::vector<float> output(latent.size());
    try {
        request_.write(reinterpret_cast<const char *>(&op), sizeof(op));
        request_.write(reinterpret_cast<const char *>(times), sizeof(times));
        request_.write(reinterpret_cast<const char *>(shape), sizeof(shape));
        send_latent(c, latent);
        request_.flush();
        if (op == 3) {
            char available = 0;
            response_.read(&available, 1);
            if (!available) return {};
        }
        response_.read(reinterpret_cast<char *>(output.data()), output.size() * sizeof(float));
    } catch (const std::ios_base::failure & e) {
        throw Error(Fault::Device, "the external Irodori DiT stopped: " + std::string(e.what()));
    }
    return output;
}

}  // namespace irodori

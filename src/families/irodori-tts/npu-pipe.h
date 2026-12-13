#pragma once

#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace irodori {

struct Conditions;

/** Sends a diffusion step or a codec window to the opt-in XDNA2 worker. */
class NpuPipe {
public:
    static std::unique_ptr<NpuPipe> open(const std::string & codec_hash);

    NpuPipe(const char * request, const char * response);
    std::vector<float> encode_text(const std::vector<int32_t> & ids, int width, float * duration = nullptr);
    bool prepare_speaker(const std::vector<float> & speaker);
    std::vector<float> decode(const std::vector<float> & latent, size_t samples);
    std::vector<float> sample(const Conditions & c, const std::vector<float> & latent, int frames, const std::vector<float> & times);
    std::vector<float> velocity(const Conditions & c, const std::vector<float> & latent, int frames, float t, float delta);

private:
    void send_latent(const Conditions & c, const std::vector<float> & latent);
    std::ofstream request_;
    std::ifstream response_;
};

}  // namespace irodori

#pragma once

#include "types.hpp"

namespace apex {

class AudioEngine {
public:
    AudioEngine();
    ~AudioEngine();

    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    void start();
    void stop();
    void update(const AudioState& state);
    void triggerSfx(SfxEvent ev, float gain = 1.0f);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace apex

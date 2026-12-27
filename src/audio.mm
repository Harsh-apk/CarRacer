#include "audio.hpp"
#include <AVFoundation/AVFoundation.h>
#include <atomic>
#include <cmath>

namespace apex {

namespace {

constexpr int kSfxQueueCap = 16;

struct SfxItem {
    uint8_t event = 0;
    float gain = 1.0f;
};

struct Voice {
    bool active = false;
    SfxEvent type = SfxEvent::CountdownTick;
    float age = 0.0f;
    float duration = 0.25f;
    float phase = 0.0f;
    float gain = 1.0f;
};

inline float fastNoise(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return (static_cast<float>(s & 0xFFFFu) / 32767.5f) - 1.0f;
}

} // namespace

struct AudioEngine::Impl {
    AVAudioEngine* engine = nil;
    AVAudioSourceNode* node = nil;
    bool running = false;

    // Lock-free atomic state written by main thread, read by audio thread
    std::atomic<float> rpmNorm{0.2f};
    std::atomic<float> throttle{0.0f};
    std::atomic<float> speedNorm{0.0f};
    std::atomic<float> driftIntensity{0.0f};
    std::atomic<float> curbIntensity{0.0f};
    std::atomic<float> offTrackIntensity{0.0f};
    std::atomic<float> boostIntensity{0.0f};
    std::atomic<float> engineActive{0.0f};
    std::atomic<bool> muted{false};

    // Single-producer single-consumer SFX ring buffer
    SfxItem sfxRing[kSfxQueueCap];
    std::atomic<int> sfxHead{0};
    std::atomic<int> sfxTail{0};

    // Audio-thread synthesis state
    float sampleRate = 48000.0f;
    float engPhase1 = 0.0f;
    float engPhase2 = 0.0f;
    float turboPhase = 0.0f;
    float curbPhase = 0.0f;
    float smoothRpm = 0.2f;
    float smoothThrottle = 0.0f;
    float smoothDrift = 0.0f;
    float smoothBoost = 0.0f;
    float smoothActive = 0.0f;
    float screechLp = 0.0f;
    float screechBp = 0.0f;
    float gravelLp = 0.0f;
    float boostLp = 0.0f;
    uint32_t rng = 0x12345678u;
    Voice voices[8];

    void renderSamples(float* outL, float* outR, AVAudioFrameCount frames) {
        // Drain SFX queue
        int tail = sfxTail.load(std::memory_order_relaxed);
        int head = sfxHead.load(std::memory_order_acquire);
        while (tail != head) {
            SfxItem item = sfxRing[tail % kSfxQueueCap];
            tail = (tail + 1) % kSfxQueueCap;
            for (auto& v : voices) {
                if (!v.active) {
                    v.active = true;
                    v.type = static_cast<SfxEvent>(item.event);
                    v.age = 0.0f;
                    v.phase = 0.0f;
                    v.gain = item.gain;
                    switch (v.type) {
                        case SfxEvent::CountdownTick: v.duration = 0.22f; break;
                        case SfxEvent::CountdownGo:   v.duration = 0.55f; break;
                        case SfxEvent::LapChime:      v.duration = 0.50f; break;
                        case SfxEvent::FinalLap:      v.duration = 0.72f; break;
                        case SfxEvent::FinishFanfare: v.duration = 1.45f; break;
                        case SfxEvent::Impact:        v.duration = 0.24f; break;
                        case SfxEvent::BoostIgnite:   v.duration = 0.34f; break;
                        case SfxEvent::GearShift:     v.duration = 0.09f; break;
                    }
                    break;
                }
            }
        }
        sfxTail.store(tail, std::memory_order_release);

        if (muted.load(std::memory_order_relaxed)) {
            for (AVAudioFrameCount i = 0; i < frames; ++i) {
                outL[i] = 0.0f;
                outR[i] = 0.0f;
            }
            return;
        }

        const float tRpm = rpmNorm.load(std::memory_order_relaxed);
        const float tThr = throttle.load(std::memory_order_relaxed);
        const float tSpd = speedNorm.load(std::memory_order_relaxed);
        const float tDrf = driftIntensity.load(std::memory_order_relaxed);
        const float tCrb = curbIntensity.load(std::memory_order_relaxed);
        const float tOff = offTrackIntensity.load(std::memory_order_relaxed);
        const float tBst = boostIntensity.load(std::memory_order_relaxed);
        const float tAct = engineActive.load(std::memory_order_relaxed);

        const float dt = 1.0f / sampleRate;
        const float smoothK = 1.0f - std::exp(-18.0f * dt);

        for (AVAudioFrameCount i = 0; i < frames; ++i) {
            smoothRpm += (tRpm - smoothRpm) * smoothK;
            smoothThrottle += (tThr - smoothThrottle) * smoothK;
            smoothDrift += (tDrf - smoothDrift) * smoothK;
            smoothBoost += (tBst - smoothBoost) * smoothK;
            smoothActive += (tAct - smoothActive) * (smoothK * 0.5f);

            float noise = fastNoise(rng);
            float sample = 0.0f;

            // 1. Sporty multi-harmonic GT engine synthesizer
            if (smoothActive > 0.002f) {
                float freq = 58.0f + smoothRpm * 210.0f + smoothBoost * 28.0f;
                engPhase1 += freq * dt;
                engPhase2 += (freq * 1.997f) * dt;
                turboPhase += (720.0f + smoothRpm * 1650.0f + smoothBoost * 800.0f) * dt;
                if (engPhase1 >= 1.0f) engPhase1 -= 1.0f;
                if (engPhase2 >= 1.0f) engPhase2 -= 1.0f;
                if (turboPhase >= 1.0f) turboPhase -= 1.0f;

                float saw1 = (engPhase1 * 2.0f - 1.0f);
                float sub = std::sin(engPhase1 * kTwoPi * 0.5f);
                float harm2 = std::sin(engPhase2 * kTwoPi);
                float harm3 = std::sin(engPhase1 * kTwoPi * 3.0f);

                float engRaw = 0.36f * sub + 0.30f * saw1 + 0.20f * harm2 + 0.14f * harm3;
                float loadGain = (0.11f + 0.12f * smoothThrottle + 0.04f * tSpd) * smoothActive;
                // Subtle exhaust grit at high RPM
                float grit = noise * 0.08f * smoothThrottle * smoothRpm * smoothActive;
                // Soft turbo whine
                float whine = std::sin(turboPhase * kTwoPi) * (0.015f * smoothRpm + 0.030f * smoothBoost) * smoothActive;
                sample += engRaw * loadGain + grit + whine;
            }

            // 2. Tire screech (bandpass filtered noise modulated by drift)
            if (smoothDrift > 0.02f) {
                float f = 0.24f + 0.07f * std::sin(engPhase1 * 6.28f);
                screechLp += f * (noise - screechLp);
                float hp = noise - screechLp;
                screechBp += 0.32f * (hp - screechBp);
                sample += screechBp * smoothDrift * 0.20f * smoothActive;
            }

            // 3. Curb rumble (rhythmic low thump)
            if (tCrb > 0.05f && smoothActive > 0.01f) {
                curbPhase += (26.0f + 22.0f * tSpd) * dt;
                if (curbPhase >= 1.0f) curbPhase -= 1.0f;
                float thump = (curbPhase < 0.45f) ? std::sin(curbPhase / 0.45f * kPi) : 0.0f;
                sample += thump * tCrb * 0.18f;
            }

            // 4. Off-track gravel wash
            if (tOff > 0.04f && smoothActive > 0.01f) {
                gravelLp += 0.18f * (noise - gravelLp);
                sample += gravelLp * tOff * 0.14f;
            }

            // 5. Nitro boost jet whoosh
            if (smoothBoost > 0.02f) {
                boostLp += 0.28f * (noise - boostLp);
                sample += boostLp * smoothBoost * 0.24f;
            }

            // 6. One-shot SFX voices
            for (auto& v : voices) {
                if (!v.active) continue;
                v.age += dt;
                if (v.age >= v.duration) {
                    v.active = false;
                    continue;
                }
                float t = v.age / v.duration;
                float env = 1.0f - t;
                float out = 0.0f;
                switch (v.type) {
                    case SfxEvent::CountdownTick:
                        v.phase += 520.0f * dt;
                        out = std::sin(v.phase * kTwoPi) * env * env * 0.24f;
                        break;
                    case SfxEvent::CountdownGo:
                        v.phase += 1046.5f * dt;
                        out = (std::sin(v.phase * kTwoPi) + 0.5f * std::sin(v.phase * kTwoPi * 1.5f)) * env * 0.22f;
                        break;
                    case SfxEvent::LapChime: {
                        float f = (t < 0.35f) ? 659.25f : 880.0f;
                        v.phase += f * dt;
                        out = std::sin(v.phase * kTwoPi) * env * 0.20f;
                        break;
                    }
                    case SfxEvent::FinalLap: {
                        float f = (t < 0.25f) ? 587.3f : (t < 0.5f ? 880.0f : 1174.6f);
                        v.phase += f * dt;
                        out = std::sin(v.phase * kTwoPi) * env * 0.22f;
                        break;
                    }
                    case SfxEvent::FinishFanfare: {
                        float notes[4] = {523.25f, 659.25f, 783.99f, 1046.5f};
                        int idx = std::min(3, static_cast<int>(t * 4.0f));
                        v.phase += notes[idx] * dt;
                        out = (std::sin(v.phase * kTwoPi) + 0.35f * std::sin(v.phase * kTwoPi * 2.0f)) * (1.0f - t * 0.7f) * 0.20f;
                        break;
                    }
                    case SfxEvent::Impact: {
                        float f = 140.0f * (1.0f - t * 0.65f);
                        v.phase += f * dt;
                        out = (std::sin(v.phase * kTwoPi) * 0.7f + noise * 0.45f) * env * env * 0.32f;
                        break;
                    }
                    case SfxEvent::BoostIgnite: {
                        float f = 220.0f + t * 520.0f;
                        v.phase += f * dt;
                        out = (std::sin(v.phase * kTwoPi) * 0.35f + noise * 0.35f) * env * 0.24f;
                        break;
                    }
                    case SfxEvent::GearShift: {
                        v.phase += 110.0f * dt;
                        out = (std::sin(v.phase * kTwoPi) * 0.4f + noise * 0.25f) * env * env * 0.16f;
                        break;
                    }
                }
                sample += out * v.gain;
            }

            // Soft limiter to prevent clipping
            sample = std::tanh(sample * 1.15f) * 0.78f;
            outL[i] = sample;
            outR[i] = sample;
        }
    }
};

AudioEngine::AudioEngine() : impl_(new Impl()) {}

AudioEngine::~AudioEngine() {
    stop();
    delete impl_;
}

void AudioEngine::start() {
    if (impl_->running) return;
    impl_->engine = [[AVAudioEngine alloc] init];
    AVAudioMixerNode* mainMixer = impl_->engine.mainMixerNode;
    AVAudioFormat* outFmt = [mainMixer outputFormatForBus:0];
    double sr = outFmt.sampleRate > 1000.0 ? outFmt.sampleRate : 48000.0;
    impl_->sampleRate = static_cast<float>(sr);

    AVAudioFormat* fmt = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:sr channels:2];
    Impl* raw = impl_;
    impl_->node = [[AVAudioSourceNode alloc] initWithFormat:fmt
                                                renderBlock:^OSStatus(BOOL* isSilence,
                                                                      const AudioTimeStamp* ts,
                                                                      AVAudioFrameCount frameCount,
                                                                      AudioBufferList* outputData) {
        if (outputData->mNumberBuffers >= 2) {
            float* l = static_cast<float*>(outputData->mBuffers[0].mData);
            float* r = static_cast<float*>(outputData->mBuffers[1].mData);
            raw->renderSamples(l, r, frameCount);
        } else if (outputData->mNumberBuffers == 1) {
            float* l = static_cast<float*>(outputData->mBuffers[0].mData);
            raw->renderSamples(l, l, frameCount);
        }
        return noErr;
    }];

    [impl_->engine attachNode:impl_->node];
    [impl_->engine connect:impl_->node to:mainMixer format:fmt];
    NSError* err = nil;
    if ([impl_->engine startAndReturnError:&err]) {
        impl_->running = true;
    } else {
        NSLog(@"AudioEngine start failed: %@", err);
    }
}

void AudioEngine::stop() {
    if (impl_->running && impl_->engine) {
        [impl_->engine stop];
        impl_->running = false;
    }
}

void AudioEngine::update(const AudioState& state) {
    impl_->rpmNorm.store(state.rpmNorm, std::memory_order_relaxed);
    impl_->throttle.store(state.throttle, std::memory_order_relaxed);
    impl_->speedNorm.store(state.speedNorm, std::memory_order_relaxed);
    impl_->driftIntensity.store(state.driftIntensity, std::memory_order_relaxed);
    impl_->curbIntensity.store(state.curbIntensity, std::memory_order_relaxed);
    impl_->offTrackIntensity.store(state.offTrackIntensity, std::memory_order_relaxed);
    impl_->boostIntensity.store(state.boostIntensity, std::memory_order_relaxed);
    impl_->engineActive.store(state.engineActive, std::memory_order_relaxed);
    impl_->muted.store(state.muted, std::memory_order_relaxed);
}

void AudioEngine::triggerSfx(SfxEvent ev, float gain) {
    int head = impl_->sfxHead.load(std::memory_order_relaxed);
    int next = (head + 1) % kSfxQueueCap;
    if (next == impl_->sfxTail.load(std::memory_order_acquire)) return;
    impl_->sfxRing[head] = {static_cast<uint8_t>(ev), gain};
    impl_->sfxHead.store(next, std::memory_order_release);
}

} // namespace apex

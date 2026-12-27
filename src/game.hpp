#pragma once

#include "track.hpp"
#include "types.hpp"
#include <array>
#include <functional>
#include <vector>

namespace apex {

struct CarState {
    int id = 0;
    int specIndex = 0;
    bool isPlayer = false;
    char name[32] = {};

    // Physics
    Vec3 pos;
    Vec3 vel;
    float yaw = 0.0f;          // 0 = +Z; increasing turns LEFT (+X)
    float speed = 0.0f;        // signed forward speed
    float lateralSpeed = 0.0f; // signed speed along screen-right axis
    float steerAngle = 0.0f;   // visual/physics steer angle (rad)
    float wheelSpin = 0.0f;    // wheel rotation (rad)
    float throttle = 0.0f;
    float brake = 0.0f;
    bool boosting = false;
    bool drifting = false;
    float driftIntensity = 0.0f;
    float driftAngle = 0.0f;
    float boostGauge = 1.0f;   // [0..1]
    float driftAccum = 0.0f;
    float driftScore = 0.0f;

    // Suspension visual lean
    float pitchLean = 0.0f;
    float rollLean = 0.0f;

    // Audio/gear state
    int gear = 1;
    float rpmNorm = 0.15f;
    float shiftDip = 0.0f;

    // Track state
    int lastSegIndex = 0;
    float trackS = 0.0f;
    float lateralOffset = 0.0f;
    bool onCurb = false;
    bool offTrack = false;
    bool wrongWay = false;
    bool wallScraping = false;
    Vec3 groundUp = {0, 1, 0};
    Vec3 groundFwd = {0, 0, 1};
    Vec3 trackTangent = {0, 0, 1};

    // Race progression
    int lap = 1;
    float progress = 0.0f; // continuous distance metric for standings
    float lapStartTime = 0.0f;
    float currentLapTime = 0.0f;
    float bestLapTime = 0.0f;
    float finishTime = 0.0f;
    float topSpeed = 0.0f;
    bool finished = false;
    bool passedHalfway = false;
    int position = 1;

    // AI tuning
    float aiLaneOffset = 0.0f;
    float aiLaneTimer = 0.0f;
    float aiSkill = 1.0f;

    // Visual world matrix helper
    Mat4 buildModelMatrix() const;
    Vec3 forwardDir() const { return {std::sin(yaw), 0.0f, std::cos(yaw)}; }
    Vec3 screenRightDir() const { return {-std::cos(yaw), 0.0f, std::sin(yaw)}; }
};

struct Particle {
    Vec3 pos;
    Vec3 vel;
    Vec3 color;
    float alpha = 1.0f;
    float size = 0.5f;
    float sizeGrowth = 1.0f;
    float age = 0.0f;
    float life = 1.0f;
    bool additive = false;
};

struct SkidQuad {
    Vec3 a, b, c, d;
    float alpha = 0.0f;
};

struct CameraState {
    Vec3 pos = {0, 5, -10};
    Vec3 target = {0, 1, 0};
    Vec3 up = {0, 1, 0};
    float fovDeg = 64.0f;
    float shake = 0.0f;
    float roll = 0.0f;
    float attractAngle = 0.0f;
    bool initialized = false;
};

class GameEngine {
public:
    using SfxCallback = std::function<void(SfxEvent, float)>;
    using TrackChangedCallback = std::function<void(const TrackData&)>;

    GameEngine();

    void setSfxCallback(SfxCallback cb) { sfxCb_ = std::move(cb); }
    void setTrackChangedCallback(TrackChangedCallback cb) { trackChangedCb_ = std::move(cb); }

    void loadTrack(int trackIndex);
    void selectCar(int carIndex);
    void selectLaps(int laps);
    void startRace();
    void restartRace();
    void togglePause();
    void returnToMenu();
    void cycleCameraMode();
    void toggleMute();
    void nextTrackAndRace();

    void update(float rawDt, const InputState& input);

    const TrackData& track() const { return track_; }
    const std::array<CarState, kNumCars>& cars() const { return cars_; }
    const CameraState& camera() const { return camera_; }
    const std::vector<Particle>& particles() const { return particles_; }
    const std::vector<SkidQuad>& skidMarks() const { return skidMarks_; }
    GamePhase phase() const { return phase_; }
    float worldTime() const { return worldTime_; }
    float countdownTimer() const { return countdownTimer_; }
    bool muted() const { return muted_; }

    HudSnapshot buildHudSnapshot(float fps) const;
    AudioState buildAudioState() const;

    // Last skid prev positions per car wheel (for renderer ribbon continuity)
    std::array<std::array<Vec3, 2>, kNumCars> prevRearWheelPos{};
    std::array<std::array<bool, 2>, kNumCars> prevRearWheelValid{};

private:
    void fixedStep(float dt, const InputState& input);
    void resetCarsToGrid();
    void stepCarPhysics(CarState& car, const InputState& input, float dt);
    InputState computeAiInput(CarState& car, float dt);
    void resolveCarCollisions();
    void updateStandings();
    void updateCamera(float dt);
    void emitCarParticles(CarState& car, float dt);
    void addParticle(const Particle& p);
    void addSkid(const Vec3& p0, const Vec3& p1, const Vec3& right, const Vec3& up, float alpha);
    void updateParticles(float dt);

    void loadRecords();
    void saveRecords();
    void emitSfx(SfxEvent ev, float gain = 1.0f);

    TrackData track_;
    std::array<CarState, kNumCars> cars_;
    CameraState camera_;
    std::vector<Particle> particles_;
    std::vector<SkidQuad> skidMarks_;
    size_t skidCursor_ = 0;

    GamePhase phase_ = GamePhase::Menu;
    CameraMode cameraMode_ = CameraMode::CloseChase;
    int trackIndex_ = 0;
    int carIndex_ = 0;
    int lapCountTarget_ = 3;

    float accumulator_ = 0.0f;
    float worldTime_ = 0.0f;
    float raceTime_ = 0.0f;
    float countdownTimer_ = 0.0f;
    int lastCountdownInt_ = 4;
    float goBannerTimer_ = 0.0f;
    float lapBannerTimer_ = 0.0f;
    char lapBannerText_[48] = {};
    bool muted_ = false;
    bool prevBoosting_ = false;

    std::array<float, kNumTracks> bestLapRecords_{};
    Rng rng_{0x51A9F21Du};

    SfxCallback sfxCb_;
    TrackChangedCallback trackChangedCb_;
};

} // namespace apex

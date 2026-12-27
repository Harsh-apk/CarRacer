#include "game.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sys/stat.h>

namespace apex {

namespace {

constexpr size_t kMaxParticles = 700;
constexpr size_t kMaxSkidQuads = 650;
constexpr float kFixedDt = 1.0f / 120.0f;

const char* kAiNames[3] = {"KAI VEX", "ELENA S.", "MARCO R."};

std::string recordsFilePath() {
    const char* home = std::getenv("HOME");
    if (!home) return "";
    std::string dir = std::string(home) + "/Library/Application Support/ApexRush";
    mkdir(dir.c_str(), 0755);
    return dir + "/records.txt";
}

} // namespace

Mat4 CarState::buildModelMatrix() const {
    // Ground-aligned right-handed basis:
    // +Z = car forward aligned with road slope, +Y = road up, +X = cross(up, fwd) (screen-left, det = +1)
    Vec3 flatFwd = forwardDir();
    Vec3 up = normalize(groundUp);
    Vec3 fwd = flatFwd - up * dot(flatFwd, up);
    if (lengthSq(fwd) < 1e-5f) fwd = {0, 0, 1};
    else fwd = normalize(fwd);
    Vec3 xLeft = normalize(cross(up, fwd));
    up = normalize(cross(fwd, xLeft));

    Mat4 basis = Mat4::fromBasis(xLeft, up, fwd, pos);
    Mat4 lean = Mat4::rotationZ(rollLean) * Mat4::rotationX(pitchLean);
    return basis * lean;
}

GameEngine::GameEngine() {
    particles_.reserve(kMaxParticles);
    skidMarks_.reserve(kMaxSkidQuads);
    loadRecords();
    loadTrack(0);
}

void GameEngine::loadRecords() {
    bestLapRecords_.fill(0.0f);
    std::string path = recordsFilePath();
    if (path.empty()) return;
    std::ifstream in(path);
    if (!in.is_open()) return;
    for (int i = 0; i < kNumTracks; ++i) {
        if (!(in >> bestLapRecords_[i])) break;
    }
}

void GameEngine::saveRecords() {
    std::string path = recordsFilePath();
    if (path.empty()) return;
    std::ofstream out(path);
    if (!out.is_open()) return;
    for (int i = 0; i < kNumTracks; ++i) {
        out << bestLapRecords_[i] << "\n";
    }
}

void GameEngine::emitSfx(SfxEvent ev, float gain) {
    if (sfxCb_ && !muted_) sfxCb_(ev, gain);
}

void GameEngine::loadTrack(int trackIndex) {
    trackIndex_ = std::max(0, std::min(kNumTracks - 1, trackIndex));
    track_ = buildTrack(trackIndex_);
    particles_.clear();
    skidMarks_.clear();
    skidCursor_ = 0;
    resetCarsToGrid();
    camera_.initialized = false;
    if (trackChangedCb_) trackChangedCb_(track_);
}

void GameEngine::selectCar(int carIndex) {
    carIndex_ = std::max(0, std::min(kNumCarSpecs - 1, carIndex));
    resetCarsToGrid();
}

void GameEngine::selectLaps(int laps) {
    if (laps == 2 || laps == 3 || laps == 5) {
        lapCountTarget_ = laps;
    }
}

void GameEngine::resetCarsToGrid() {
    particles_.clear();
    skidMarks_.clear();
    skidCursor_ = 0;
    prevRearWheelValid = {};
    raceTime_ = 0.0f;
    goBannerTimer_ = 0.0f;
    lapBannerTimer_ = 0.0f;
    lapBannerText_[0] = '\0';
    prevBoosting_ = false;

    // Assign player spec + 3 distinct rival liveries
    std::array<int, kNumCars> specs;
    specs[0] = carIndex_;
    int slot = 1;
    for (int s = 0; s < kNumCarSpecs && slot < kNumCars; ++s) {
        if (s != carIndex_) specs[slot++] = s;
    }

    // Staggered 2x2 F1 starting grid just behind start line (player starts P4 for exciting overtakes in menu/race? Let's start P3!)
    const float gridS[kNumCars] = {
        track_.totalLength - 22.0f, // Player P3 row 2 left
        track_.totalLength - 13.0f, // AI 1 P1 front left
        track_.totalLength - 16.0f, // AI 2 P2 front right
        track_.totalLength - 25.0f, // AI 3 P4 row 2 right
    };
    const float gridLat[kNumCars] = {-3.4f, -3.4f, 3.4f, 3.4f};
    const float aiSkills[kNumCars] = {1.0f, 0.965f, 0.935f, 0.905f};

    for (int i = 0; i < kNumCars; ++i) {
        CarState& c = cars_[i];
        c = CarState{};
        c.id = i;
        c.specIndex = specs[i];
        c.isPlayer = (i == 0);
        if (c.isPlayer) {
            std::snprintf(c.name, sizeof(c.name), "YOU");
        } else {
            std::snprintf(c.name, sizeof(c.name), "%s", kAiNames[i - 1]);
        }

        TrackSample sp = track_.sampleAtDistance(gridS[i]);
        c.pos = sp.pos + sp.right * gridLat[i];
        c.yaw = std::atan2(sp.tangent.x, sp.tangent.z);
        c.groundUp = sp.up;
        c.groundFwd = sp.tangent;
        c.trackTangent = sp.tangent;
        c.trackS = sp.s;
        c.lateralOffset = gridLat[i];
        c.boostGauge = 0.65f; // Start with some nitro juice!
        c.lap = 1;
        c.progress = -(track_.totalLength - gridS[i]); // negative just behind line
        c.aiSkill = aiSkills[i];
        c.aiLaneOffset = gridLat[i];
        c.aiLaneTimer = rng_.range(2.0f, 5.0f);

        TrackQuery q = track_.queryClosest(c.pos, -1);
        c.lastSegIndex = q.segmentIndex;
        c.position = (i == 0) ? 3 : (i == 1) ? 1 : (i == 2) ? 2 : 4;
    }
    updateStandings();
}

void GameEngine::startRace() {
    resetCarsToGrid();
    phase_ = GamePhase::Countdown;
    countdownTimer_ = 3.25f;
    lastCountdownInt_ = 4;
    camera_.initialized = false;
}

void GameEngine::restartRace() {
    startRace();
}

void GameEngine::togglePause() {
    if (phase_ == GamePhase::Racing || phase_ == GamePhase::Countdown) {
        phase_ = GamePhase::Paused;
    } else if (phase_ == GamePhase::Paused) {
        phase_ = (countdownTimer_ > 0.0f) ? GamePhase::Countdown : GamePhase::Racing;
    }
}

void GameEngine::returnToMenu() {
    phase_ = GamePhase::Menu;
    resetCarsToGrid();
    camera_.initialized = false;
}

void GameEngine::cycleCameraMode() {
    int next = (static_cast<int>(cameraMode_) + 1) % 3;
    cameraMode_ = static_cast<CameraMode>(next);
}

void GameEngine::toggleMute() {
    muted_ = !muted_;
}

void GameEngine::nextTrackAndRace() {
    loadTrack((trackIndex_ + 1) % kNumTracks);
    startRace();
}

void GameEngine::update(float rawDt, const InputState& input) {
    float dt = clampf(rawDt, 0.0f, 0.05f);
    if (phase_ == GamePhase::Paused) return;

    worldTime_ += dt;
    accumulator_ += dt;

    int steps = 0;
    while (accumulator_ >= kFixedDt && steps < 8) {
        fixedStep(kFixedDt, input);
        accumulator_ -= kFixedDt;
        ++steps;
    }

    updateCamera(dt);
}

void GameEngine::fixedStep(float dt, const InputState& input) {
    if (goBannerTimer_ > 0.0f) goBannerTimer_ = std::max(0.0f, goBannerTimer_ - dt);
    if (lapBannerTimer_ > 0.0f) lapBannerTimer_ = std::max(0.0f, lapBannerTimer_ - dt);

    if (phase_ == GamePhase::Countdown) {
        countdownTimer_ -= dt;
        int curInt = static_cast<int>(std::ceil(countdownTimer_));
        if (curInt < lastCountdownInt_ && curInt >= 1 && curInt <= 3) {
            lastCountdownInt_ = curInt;
            emitSfx(SfxEvent::CountdownTick, 0.9f);
        }
        // Subtle revving feel during countdown
        CarState& player = cars_[0];
        player.throttle = input.throttle ? 1.0f : 0.0f;
        player.rpmNorm = dampf(player.rpmNorm, input.throttle ? 0.88f : 0.22f, 8.0f, dt);
        player.pos.y = track_.queryClosest(player.pos, player.lastSegIndex).pos.y;
        for (int i = 1; i < kNumCars; ++i) {
            cars_[i].rpmNorm = dampf(cars_[i].rpmNorm, 0.55f + 0.2f * std::sin(worldTime_ * 9.0f + i), 6.0f, dt);
        }
        if (countdownTimer_ <= 0.0f) {
            countdownTimer_ = 0.0f;
            phase_ = GamePhase::Racing;
            goBannerTimer_ = 1.4f;
            emitSfx(SfxEvent::CountdownGo, 1.0f);
            // Tiny launch boost if holding throttle cleanly
            if (input.throttle) {
                player.vel += player.forwardDir() * 14.0f;
                player.speed = 14.0f;
                camera_.shake = std::max(camera_.shake, 0.28f);
            }
        }
        updateParticles(dt);
        return;
    }

    if (phase_ == GamePhase::Racing) {
        raceTime_ += dt;
    }

    for (auto& car : cars_) {
        InputState ci;
        if (phase_ == GamePhase::Menu || phase_ == GamePhase::Finished || !car.isPlayer || car.finished) {
            ci = computeAiInput(car, dt);
        } else {
            ci = input;
        }
        stepCarPhysics(car, ci, dt);
        emitCarParticles(car, dt);
    }

    resolveCarCollisions();
    updateStandings();
    updateParticles(dt);

    // Boost ignite edge trigger for player SFX
    bool nowBoosting = cars_[0].boosting && phase_ == GamePhase::Racing;
    if (nowBoosting && !prevBoosting_) {
        emitSfx(SfxEvent::BoostIgnite, 0.85f);
        camera_.shake = std::max(camera_.shake, 0.22f);
    }
    prevBoosting_ = nowBoosting;
}

InputState GameEngine::computeAiInput(CarState& car, float dt) {
    InputState in;
    const CarSpec& spec = kCarSpecs[car.specIndex];

    car.aiLaneTimer -= dt;
    if (car.aiLaneTimer <= 0.0f) {
        car.aiLaneTimer = rng_.range(2.2f, 5.2f);
        car.aiLaneOffset = rng_.range(-track_.roadHalfWidth * 0.56f, track_.roadHalfWidth * 0.56f);
    }

    float lookAhead = clampf(16.0f + std::fabs(car.speed) * 0.42f, 16.0f, 44.0f);
    TrackSample targetSp = track_.sampleAtDistance(car.trackS + lookAhead);
    TrackSample farSp = track_.sampleAtDistance(car.trackS + lookAhead + 24.0f);

    // Gently hug inside of upcoming corner
    float cornerBias = clampf(farSp.curvature * -90.0f, -track_.roadHalfWidth * 0.45f, track_.roadHalfWidth * 0.45f);
    float lane = lerpf(car.aiLaneOffset, cornerBias, 0.55f);
    Vec3 targetPos = targetSp.pos + targetSp.right * lane;

    Vec3 toTarget = targetPos - car.pos;
    float desiredYaw = std::atan2(toTarget.x, toTarget.z);
    float yawErr = wrapAngle(desiredYaw - car.yaw);

    // Screen-right vs left: positive yawErr means target is to the LEFT
    if (yawErr > 0.04f) in.left = true;
    if (yawErr < -0.04f) in.right = true;

    // Speed control based on upcoming curvature
    float maxCurv = std::max(std::fabs(targetSp.curvature), std::fabs(farSp.curvature));
    float targetSpeed = spec.maxSpeed * car.aiSkill;
    if (maxCurv > 0.008f) {
        targetSpeed *= clampf(1.0f - (maxCurv - 0.008f) * 28.0f, 0.48f, 0.96f);
    }

    // Gentle rubber-banding during active race so pack stays competitive and fun!
    if (phase_ == GamePhase::Racing && !car.isPlayer) {
        float gap = cars_[0].progress - car.progress; // >0 means player is ahead
        targetSpeed *= clampf(1.0f + gap * 0.0012f, 0.87f, 1.11f);
    }

    if (car.speed < targetSpeed) {
        in.throttle = true;
    } else if (car.speed > targetSpeed + 9.0f) {
        in.brake = true;
    }

    // Occasional AI boost on straights
    if (phase_ == GamePhase::Racing && !car.isPlayer && maxCurv < 0.004f &&
        car.boostGauge > 0.72f && car.speed > spec.maxSpeed * 0.78f && cars_[0].progress > car.progress) {
        in.boost = true;
    }

    // Subtle handbrake drift on tight hairpins in attract mode
    if (maxCurv > 0.017f && car.speed > 38.0f && std::fabs(yawErr) > 0.35f) {
        in.handbrake = true;
    }

    return in;
}

void GameEngine::stepCarPhysics(CarState& car, const InputState& input, float dt) {
    const CarSpec& spec = kCarSpecs[car.specIndex];

    float th = input.throttle ? 1.0f : 0.0f;
    float br = input.brake ? 1.0f : 0.0f;
    float steerInput = (input.left ? 1.0f : 0.0f) - (input.right ? 1.0f : 0.0f);

    car.throttle = th;
    car.brake = br;

    Vec3 fwd = car.forwardDir();
    Vec3 right = car.screenRightDir(); // screen-right = {-cos(yaw), 0, sin(yaw)}

    // Decompose velocity into car-local forward and lateral components
    float vFwd = dot(car.vel, fwd);
    float vLat = dot(car.vel, right);

    // Steering smoothing + speed sensitivity
    float speedFactor = smoothstepf(0.5f, 12.0f, std::fabs(vFwd));
    float maxSteerAtSpeed = lerpf(0.62f, 0.34f, clampf(std::fabs(vFwd) / spec.maxSpeed, 0.0f, 1.0f));
    float targetSteer = steerInput * maxSteerAtSpeed * spec.handling;
    car.steerAngle = dampf(car.steerAngle, targetSteer, 11.0f, dt);

    // Nitro boost logic
    bool wantsBoost = input.boost && car.boostGauge > 0.02f && (th > 0.1f || vFwd > 5.0f);
    car.boosting = wantsBoost;
    if (car.boosting) {
        car.boostGauge = std::max(0.0f, car.boostGauge - 0.30f * dt);
    } else {
        // Gentle passive trickle recharge when racing clean
        car.boostGauge = std::min(1.0f, car.boostGauge + 0.018f * dt);
    }

    // Drift detection & feel
    bool canDrift = (std::fabs(vFwd) > 19.0f) && (std::fabs(steerInput) > 0.1f || std::fabs(vLat) > 4.5f);
    bool handbrakeDrift = input.handbrake && canDrift;
    if (handbrakeDrift || (std::fabs(vLat) > 6.5f && std::fabs(vFwd) > 20.0f)) {
        car.drifting = true;
    } else if (std::fabs(vLat) < 3.6f && !input.handbrake) {
        car.drifting = false;
    }

    float targetDrift = car.drifting ? clampf(std::fabs(vLat) / 14.0f + (input.handbrake ? 0.35f : 0.0f), 0.0f, 1.0f) : 0.0f;
    car.driftIntensity = dampf(car.driftIntensity, targetDrift, 8.0f, dt);

    // Reward drifting with Nitro Boost charge + drift score!
    if (car.drifting && !car.offTrack && vFwd > 18.0f && phase_ == GamePhase::Racing) {
        float chargeRate = 0.14f + 0.18f * car.driftIntensity;
        car.boostGauge = std::min(1.0f, car.boostGauge + chargeRate * dt);
        car.driftAccum += car.driftIntensity * vFwd * dt * 2.2f;
        car.driftScore += car.driftIntensity * vFwd * dt * 2.2f;
    } else {
        car.driftAccum = dampf(car.driftAccum, 0.0f, 5.0f, dt);
    }

    // Angular turn rate (snappy & controllable, wider slide when drifting!)
    float reverseSign = (vFwd >= -0.5f) ? 1.0f : -1.0f;
    float driftTurnBonus = car.drifting ? 1.38f : 1.0f;
    float yawRate = car.steerAngle * 3.15f * speedFactor * driftTurnBonus * reverseSign;
    car.yaw = wrapAngle(car.yaw + yawRate * dt);

    // Recompute basis after yaw update
    fwd = car.forwardDir();
    right = car.screenRightDir();

    // Acceleration, braking, reverse, boost
    float topSpeed = spec.maxSpeed * (car.boosting ? (1.28f * spec.boostPower) : 1.0f);
    if (car.offTrack) topSpeed *= 0.68f;

    float accel = 0.0f;
    if (th > 0.0f) {
        // Taper torque near top speed for realistic punchy launch & smooth ceiling
        float speedRatio = clampf(vFwd / topSpeed, 0.0f, 1.15f);
        float torqueCurve = 1.0f - 0.62f * speedRatio * speedRatio;
        accel += spec.accel * std::max(0.18f, torqueCurve) * th;
        if (car.boosting) {
            accel += 24.0f * spec.boostPower;
        }
    }
    if (br > 0.0f) {
        if (vFwd > 1.5f) {
            accel -= 46.0f * br;
        } else {
            // Smooth reverse
            if (vFwd > -22.0f) accel -= 18.0f * br;
        }
    }
    if (input.handbrake && vFwd > 5.0f) {
        accel -= 10.5f;
    }

    // Aerodynamic drag + rolling resistance
    float drag = (car.offTrack ? 0.015f : 0.0042f) * vFwd * std::fabs(vFwd);
    float rolling = (th < 0.01f && br < 0.01f) ? (vFwd * 0.55f) : (vFwd * 0.14f);
    vFwd += (accel - drag - rolling) * dt;
    vFwd = clampf(vFwd, -24.0f, topSpeed * 1.08f);

    // Lateral grip (lower while drifting so car glides cleanly through hairpins!)
    float latGrip = car.drifting ? (2.8f * spec.driftGrip) : (9.2f * spec.handling);
    if (car.offTrack) latGrip *= 0.62f;
    if (input.handbrake && std::fabs(steerInput) > 0.1f) {
        // Kick the tail gently on handbrake initiation
        vLat += steerInput * 12.0f * dt;
    }
    vLat = dampf(vLat, 0.0f, latGrip, dt);
    vLat = clampf(vLat, -28.0f, 28.0f);

    // Reconstruct world velocity & integrate position
    car.vel = fwd * vFwd + right * vLat;
    car.pos += car.vel * dt;

    car.speed = vFwd;
    car.lateralSpeed = vLat;
    car.wheelSpin += (vFwd / 0.37f) * dt;
    car.topSpeed = std::max(car.topSpeed, std::fabs(vFwd));

    // Suspension pitch/roll lean for tactile physical weight transfer!
    float targetPitch = clampf((accel - drag) * -0.0018f, -0.055f, 0.048f);
    if (car.boosting) targetPitch = -0.052f;
    float targetRoll = clampf(yawRate * clampf(std::fabs(vFwd) / 55.0f, 0.0f, 1.0f) * 0.052f, -0.085f, 0.085f);
    car.pitchLean = dampf(car.pitchLean, targetPitch, 9.0f, dt);
    car.rollLean = dampf(car.rollLean, targetRoll, 9.0f, dt);

    // Automatic 6-speed gearbox & RPM curve
    float spdNorm = clampf(std::fabs(vFwd) / (spec.maxSpeed * 1.15f), 0.0f, 1.0f);
    int newGear = 1;
    const float gearThresholds[5] = {0.16f, 0.33f, 0.50f, 0.68f, 0.85f};
    for (int g = 0; g < 5; ++g) {
        if (spdNorm > gearThresholds[g]) newGear = g + 2;
    }
    if (newGear != car.gear) {
        if (newGear > car.gear && car.isPlayer && phase_ == GamePhase::Racing && std::fabs(vFwd) > 12.0f) {
            car.shiftDip = 0.22f;
            emitSfx(SfxEvent::GearShift, 0.5f);
        }
        car.gear = newGear;
    }
    car.shiftDip = std::max(0.0f, car.shiftDip - dt * 1.8f);
    float gearLow = (car.gear == 1) ? 0.0f : gearThresholds[car.gear - 2];
    float gearHigh = (car.gear >= 6) ? 1.08f : gearThresholds[car.gear - 1];
    float inGear = clampf((spdNorm - gearLow) / std::max(gearHigh - gearLow, 0.08f), 0.0f, 1.0f);
    float targetRpm = lerpf(0.28f, 0.98f, inGear) - car.shiftDip;
    if (th < 0.05f && std::fabs(vFwd) < 4.0f) targetRpm = 0.16f;
    car.rpmNorm = dampf(car.rpmNorm, clampf(targetRpm, 0.14f, 1.0f), 11.0f, dt);

    // --- Track projection, height, curbs, off-track & guardrail collision ---
    float prevS = car.trackS;
    TrackQuery q = track_.queryClosest(car.pos, car.lastSegIndex);
    car.lastSegIndex = q.segmentIndex;
    car.trackS = q.s;
    car.lateralOffset = q.lateral;
    car.trackTangent = q.tangent;

    // Smoothly hug track surface height & slope normal
    car.pos.y = lerpf(car.pos.y, q.pos.y, 1.0f - std::exp(-24.0f * dt));
    car.groundUp = damp(car.groundUp, q.up, 14.0f, dt);
    car.groundFwd = damp(car.groundFwd, q.tangent, 14.0f, dt);

    float absLat = std::fabs(q.lateral);
    car.onCurb = (absLat > q.halfWidth - 0.5f && absLat <= q.halfWidth + 1.85f);
    car.offTrack = (absLat > q.halfWidth + 1.85f);

    // Wrong-way check
    car.wrongWay = (dot(fwd, q.tangent) < -0.35f) && (std::fabs(vFwd) > 5.0f);

    // Guardrail elastic slide collision (never gets stuck!)
    car.wallScraping = false;
    float maxLat = track_.barrierHalfWidth - 1.25f;
    if (absLat > maxLat) {
        float sideSign = (q.lateral >= 0.0f) ? 1.0f : -1.0f;
        car.pos = q.pos + q.right * (sideSign * maxLat);
        car.pos.y = q.pos.y;

        Vec3 outNormal = q.right * sideSign;
        float vn = dot(car.vel, outNormal);
        if (vn > 0.0f) {
            car.vel -= outNormal * (vn * 1.38f);
            car.vel *= 0.88f; // scrape friction
            car.wallScraping = true;
            if (car.isPlayer && vn > 4.0f && phase_ == GamePhase::Racing) {
                camera_.shake = std::max(camera_.shake, clampf(vn / 28.0f, 0.14f, 0.55f));
                emitSfx(SfxEvent::Impact, clampf(vn / 24.0f, 0.25f, 0.95f));
            }
            // Spawn wall scrape sparks!
            for (int k = 0; k < 4; ++k) {
                Particle sp;
                sp.pos = car.pos + outNormal * 1.05f + Vec3(0, 0.55f, 0);
                sp.vel = -outNormal * rng_.range(3.0f, 9.0f) - fwd * rng_.range(2.0f, 10.0f)
                       + Vec3(rng_.range(-2, 2), rng_.range(2.0f, 6.5f), rng_.range(-2, 2));
                sp.color = {1.0f, rng_.range(0.55f, 0.92f), 0.18f};
                sp.alpha = 1.0f;
                sp.size = rng_.range(0.14f, 0.28f);
                sp.sizeGrowth = -0.5f;
                sp.life = rng_.range(0.18f, 0.36f);
                sp.additive = true;
                addParticle(sp);
            }
        }
    }

    // --- Lap & checkpoint progression ---
    if (car.trackS > track_.totalLength * 0.40f && car.trackS < track_.totalLength * 0.65f) {
        car.passedHalfway = true;
    }

    // Crossed start/finish line going forward
    if (prevS > track_.totalLength * 0.82f && car.trackS < track_.totalLength * 0.18f) {
        if (car.passedHalfway && phase_ == GamePhase::Racing && !car.finished) {
            float lapTime = raceTime_ - car.lapStartTime;
            car.lapStartTime = raceTime_;
            if (car.bestLapTime <= 0.0f || lapTime < car.bestLapTime) {
                car.bestLapTime = lapTime;
            }
            if (car.isPlayer && (bestLapRecords_[trackIndex_] <= 0.0f || lapTime < bestLapRecords_[trackIndex_])) {
                bestLapRecords_[trackIndex_] = lapTime;
                saveRecords();
            }

            if (car.lap >= lapCountTarget_) {
                car.finished = true;
                car.finishTime = raceTime_;
                if (car.isPlayer) {
                    phase_ = GamePhase::Finished;
                    emitSfx(SfxEvent::FinishFanfare, 1.0f);
                }
            } else {
                car.lap += 1;
                car.passedHalfway = false;
                if (car.isPlayer) {
                    if (car.lap == lapCountTarget_) {
                        std::snprintf(lapBannerText_, sizeof(lapBannerText_), "FINAL LAP");
                        emitSfx(SfxEvent::FinalLap, 1.0f);
                    } else {
                        std::snprintf(lapBannerText_, sizeof(lapBannerText_), "LAP %d / %d", car.lap, lapCountTarget_);
                        emitSfx(SfxEvent::LapChime, 0.9f);
                    }
                    lapBannerTimer_ = 2.0f;
                }
            }
        } else if (phase_ == GamePhase::Menu) {
            car.passedHalfway = false;
        }
    }

    // Continuous progress metric (handles cars starting just behind S/F line cleanly)
    float lapDist = car.trackS;
    if (!car.passedHalfway && car.lap == 1 && car.trackS > track_.totalLength * 0.72f) {
        lapDist = car.trackS - track_.totalLength;
    }
    car.progress = (car.lap - 1) * track_.totalLength + lapDist;
    car.currentLapTime = (phase_ == GamePhase::Racing && !car.finished) ? (raceTime_ - car.lapStartTime) : 0.0f;
}

void GameEngine::resolveCarCollisions() {
    const float minSep = 2.55f;
    for (int i = 0; i < kNumCars; ++i) {
        for (int j = i + 1; j < kNumCars; ++j) {
            Vec3 diff = cars_[j].pos - cars_[i].pos;
            diff.y = 0.0f;
            float distSq = lengthSq(diff);
            if (distSq < minSep * minSep && distSq > 1e-4f) {
                float dist = std::sqrt(distSq);
                Vec3 n = diff / dist;
                float overlap = (minSep - dist) * 0.5f;
                cars_[i].pos -= n * overlap;
                cars_[j].pos += n * overlap;

                Vec3 relVel = cars_[j].vel - cars_[i].vel;
                float vn = dot(relVel, n);
                if (vn < 0.0f) {
                    float impulse = -vn * 0.65f;
                    cars_[i].vel -= n * impulse;
                    cars_[j].vel += n * impulse;
                    if ((cars_[i].isPlayer || cars_[j].isPlayer) && -vn > 3.0f && phase_ == GamePhase::Racing) {
                        camera_.shake = std::max(camera_.shake, clampf(-vn / 24.0f, 0.14f, 0.45f));
                        emitSfx(SfxEvent::Impact, clampf(-vn / 22.0f, 0.2f, 0.85f));
                    }
                }
            }
        }
    }
}

void GameEngine::updateStandings() {
    std::array<int, kNumCars> order = {0, 1, 2, 3};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const auto& ca = cars_[a];
        const auto& cb = cars_[b];
        if (ca.finished && cb.finished) return ca.finishTime < cb.finishTime;
        if (ca.finished != cb.finished) return ca.finished;
        return ca.progress > cb.progress;
    });
    for (int rank = 0; rank < kNumCars; ++rank) {
        cars_[order[rank]].position = rank + 1;
    }
}

void GameEngine::updateCamera(float dt) {
    const CarState& player = cars_[0];

    if (phase_ == GamePhase::Menu) {
        // Cinematic orbiting drone camera watching live pack race!
        camera_.attractAngle += dt * 0.18f;
        Vec3 fwd = player.forwardDir();
        float dist = 12.5f + std::sin(camera_.attractAngle * 1.4f) * 2.5f;
        float sideAng = std::sin(camera_.attractAngle) * 1.25f;
        Vec3 offset = (-fwd * std::cos(sideAng) + player.screenRightDir() * std::sin(sideAng)) * dist
                    + Vec3(0, 4.2f + std::sin(camera_.attractAngle * 2.1f) * 1.1f, 0);
        Vec3 desiredPos = player.pos + offset;
        Vec3 desiredTarget = player.pos + fwd * 3.5f + Vec3(0, 1.0f, 0);
        if (!camera_.initialized) {
            camera_.pos = desiredPos;
            camera_.target = desiredTarget;
            camera_.initialized = true;
        } else {
            camera_.pos = damp(camera_.pos, desiredPos, 4.5f, dt);
            camera_.target = damp(camera_.target, desiredTarget, 7.0f, dt);
        }
        camera_.up = {0, 1, 0};
        camera_.fovDeg = dampf(camera_.fovDeg, 58.0f, 4.0f, dt);
        camera_.roll = 0.0f;
        return;
    }

    Vec3 fwd = player.forwardDir();
    Vec3 velDir = (lengthSq(player.vel) > 16.0f) ? normalize(Vec3(player.vel.x, 0, player.vel.z)) : fwd;
    Vec3 chaseDir = normalize(lerp(fwd, velDir, 0.35f));

    Vec3 desiredPos, desiredTarget;
    float baseFov = 64.0f;

    if (cameraMode_ == CameraMode::CloseChase) {
        desiredPos = player.pos - chaseDir * 7.8f + Vec3(0, 3.15f, 0);
        desiredTarget = player.pos + fwd * 8.5f + Vec3(0, 1.15f, 0);
        baseFov = 64.0f;
    } else if (cameraMode_ == CameraMode::FarChase) {
        desiredPos = player.pos - chaseDir * 11.4f + Vec3(0, 4.65f, 0);
        desiredTarget = player.pos + fwd * 10.5f + Vec3(0, 1.15f, 0);
        baseFov = 62.0f;
    } else {
        // Hood / bumper cam
        desiredPos = player.pos + fwd * 1.15f + Vec3(0, 1.25f, 0);
        desiredTarget = player.pos + fwd * 22.0f + Vec3(0, 0.95f, 0);
        baseFov = 72.0f;
    }

    if (!camera_.initialized) {
        camera_.pos = desiredPos;
        camera_.target = desiredTarget;
        camera_.initialized = true;
    } else {
        float posLambda = (cameraMode_ == CameraMode::Hood) ? 34.0f : 11.0f;
        float tgtLambda = (cameraMode_ == CameraMode::Hood) ? 38.0f : 15.0f;
        camera_.pos = damp(camera_.pos, desiredPos, posLambda, dt);
        camera_.target = damp(camera_.target, desiredTarget, tgtLambda, dt);
    }

    // Dynamic speed + nitro FOV kick
    float speedRatio = clampf(std::fabs(player.speed) / 80.0f, 0.0f, 1.2f);
    float targetFov = baseFov + speedRatio * 10.0f + (player.boosting ? 11.0f : 0.0f);
    camera_.fovDeg = dampf(camera_.fovDeg, targetFov, 7.0f, dt);

    // Subtle dynamic roll when drifting/turning
    float targetRoll = clampf(player.rollLean * 0.45f, -0.045f, 0.045f);
    camera_.roll = dampf(camera_.roll, targetRoll, 7.0f, dt);

    // Decay impact / curb / boost shake
    if (player.onCurb && std::fabs(player.speed) > 15.0f && phase_ == GamePhase::Racing) {
        camera_.shake = std::max(camera_.shake, 0.075f);
    }
    if (player.boosting && phase_ == GamePhase::Racing) {
        camera_.shake = std::max(camera_.shake, 0.06f);
    }
    camera_.shake = std::max(0.0f, camera_.shake - dt * 1.4f);
    if (camera_.shake > 0.001f) {
        float amp = camera_.shake * 0.35f;
        camera_.pos.x += std::sin(worldTime_ * 63.0f) * amp;
        camera_.pos.y += std::cos(worldTime_ * 71.0f) * amp * 0.8f;
    }

    Vec3 camRight = normalize(cross(normalize(camera_.target - camera_.pos), Vec3(0, 1, 0)));
    Vec3 baseUp = normalize(cross(camRight, normalize(camera_.target - camera_.pos)));
    camera_.up = normalize(baseUp * std::cos(camera_.roll) + camRight * std::sin(camera_.roll));
}

void GameEngine::addParticle(const Particle& p) {
    if (particles_.size() < kMaxParticles) {
        particles_.push_back(p);
    } else {
        // Recycle oldest slot
        particles_[rng_.nextU32() % particles_.size()] = p;
    }
}

void GameEngine::addSkid(const Vec3& p0, const Vec3& p1, const Vec3& right, const Vec3& up, float alpha) {
    float hw = 0.17f;
    Vec3 lift = up * 0.038f;
    SkidQuad sq;
    sq.a = p0 - right * hw + lift;
    sq.b = p0 + right * hw + lift;
    sq.c = p1 + right * hw + lift;
    sq.d = p1 - right * hw + lift;
    sq.alpha = alpha;

    if (skidMarks_.size() < kMaxSkidQuads) {
        skidMarks_.push_back(sq);
    } else {
        skidMarks_[skidCursor_] = sq;
        skidCursor_ = (skidCursor_ + 1) % kMaxSkidQuads;
    }
}

void GameEngine::emitCarParticles(CarState& car, float dt) {
    Vec3 fwd = car.forwardDir();
    Vec3 rgt = car.screenRightDir();
    Vec3 wheelPos[2] = {
        car.pos - fwd * 1.32f - rgt * 0.92f,
        car.pos - fwd * 1.32f + rgt * 0.92f
    };

    // Tire smoke & persistent skid marks when drifting or braking hard
    bool leavingMarks = (car.drifting || (car.brake > 0.6f && car.speed > 26.0f)) && !car.offTrack;
    for (int w = 0; w < 2; ++w) {
        if (leavingMarks) {
            if (prevRearWheelValid[car.id][w]) {
                float d = length(wheelPos[w] - prevRearWheelPos[car.id][w]);
                if (d > 0.25f && d < 5.0f) {
                    addSkid(prevRearWheelPos[car.id][w], wheelPos[w], rgt, car.groundUp,
                            clampf(0.28f + car.driftIntensity * 0.45f, 0.25f, 0.72f));
                    prevRearWheelPos[car.id][w] = wheelPos[w];
                }
            } else {
                prevRearWheelPos[car.id][w] = wheelPos[w];
                prevRearWheelValid[car.id][w] = true;
            }
            if (rng_.next01() < 0.78f * (dt * 60.0f)) {
                Particle sm;
                sm.pos = wheelPos[w] + Vec3(0, 0.22f, 0);
                sm.vel = Vec3(rng_.range(-1.2f, 1.2f), rng_.range(0.6f, 2.2f), rng_.range(-1.2f, 1.2f));
                sm.color = {0.88f, 0.89f, 0.92f};
                sm.alpha = 0.26f + car.driftIntensity * 0.24f;
                sm.size = rng_.range(0.32f, 0.56f);
                sm.sizeGrowth = 2.6f;
                sm.life = rng_.range(0.45f, 0.85f);
                sm.additive = false;
                addParticle(sm);
            }
        } else {
            prevRearWheelValid[car.id][w] = false;
        }

        // Grass/dirt dust when off-track
        if (car.offTrack && std::fabs(car.speed) > 8.0f && rng_.next01() < 0.65f * (dt * 60.0f)) {
            Particle ds;
            ds.pos = wheelPos[w] + Vec3(0, 0.18f, 0);
            ds.vel = -fwd * rng_.range(1.0f, 3.5f) + Vec3(rng_.range(-1.5f, 1.5f), rng_.range(1.0f, 3.0f), rng_.range(-1.5f, 1.5f));
            ds.color = {0.62f, 0.54f, 0.36f};
            ds.alpha = 0.35f;
            ds.size = rng_.range(0.38f, 0.68f);
            ds.sizeGrowth = 2.4f;
            ds.life = rng_.range(0.40f, 0.72f);
            addParticle(ds);
        }
    }

    // Nitro exhaust sparks/ember trail
    if (car.boosting && rng_.next01() < 0.95f * (dt * 60.0f)) {
        for (float sx : {-0.36f, 0.36f}) {
            Particle fp;
            fp.pos = car.pos - fwd * 2.45f + rgt * sx + Vec3(0, 0.30f, 0);
            fp.vel = -fwd * rng_.range(4.0f, 11.0f) + Vec3(rng_.range(-0.8f, 0.8f), rng_.range(-0.2f, 0.9f), rng_.range(-0.8f, 0.8f));
            bool cyan = (rng_.next01() < 0.55f);
            fp.color = cyan ? Vec3(0.22f, 0.88f, 1.0f) : Vec3(1.0f, 0.58f, 0.16f);
            fp.alpha = 0.85f;
            fp.size = rng_.range(0.22f, 0.38f);
            fp.sizeGrowth = -0.35f;
            fp.life = rng_.range(0.14f, 0.28f);
            fp.additive = true;
            addParticle(fp);
        }
    }
}

void GameEngine::updateParticles(float dt) {
    size_t write = 0;
    for (size_t i = 0; i < particles_.size(); ++i) {
        Particle& p = particles_[i];
        p.age += dt;
        if (p.age >= p.life) continue;
        p.pos += p.vel * dt;
        p.vel *= (1.0f - 2.4f * dt);
        p.size = std::max(0.05f, p.size + p.sizeGrowth * dt);
        particles_[write++] = p;
    }
    particles_.resize(write);
}

HudSnapshot GameEngine::buildHudSnapshot(float fps) const {
    const CarState& p = cars_[0];
    const CarSpec& spec = kCarSpecs[p.specIndex];

    HudSnapshot h;
    h.phase = phase_;
    h.cameraMode = cameraMode_;
    h.trackIndex = trackIndex_;
    h.carIndex = carIndex_;
    h.lapCountTarget = lapCountTarget_;

    h.position = p.position;
    h.lap = std::min(p.lap, lapCountTarget_);
    h.totalCars = kNumCars;
    h.speedKmh = std::fabs(p.speed) * 3.6f;
    h.maxSpeedKmh = spec.maxSpeed * 3.6f * 1.25f;
    h.rpmNorm = p.rpmNorm;
    h.gear = (p.speed < -0.6f) ? 0 : p.gear; // 0 = Reverse
    h.boostNorm = p.boostGauge;
    h.boosting = p.boosting;
    h.drifting = p.drifting;
    h.driftCharge = clampf(p.driftAccum / 120.0f, 0.0f, 1.0f);
    h.wrongWay = p.wrongWay && phase_ == GamePhase::Racing;
    h.offTrack = p.offTrack && phase_ == GamePhase::Racing;
    h.muted = muted_;

    h.raceTime = raceTime_;
    h.currentLapTime = p.currentLapTime;
    h.bestLapTime = p.bestLapTime;
    h.recordBestLap = bestLapRecords_[trackIndex_];
    h.topSpeedKmh = p.topSpeed * 3.6f;
    h.driftScore = static_cast<int>(p.driftScore);

    h.countdownTimer = countdownTimer_;
    h.goBannerTimer = goBannerTimer_;
    h.lapBannerTimer = lapBannerTimer_;
    std::snprintf(h.lapBannerText, sizeof(h.lapBannerText), "%s", lapBannerText_);
    h.fps = fps;

    h.minimapTrack = track_.minimapOutline;
    for (int i = 0; i < kNumCars; ++i) {
        const auto& c = cars_[i];
        Vec2 mp = track_.worldToMinimap(c.pos.x, c.pos.z);
        const auto& cs = kCarSpecs[c.specIndex];
        h.minimapCars[i] = {mp.x, mp.y, cs.bodyColor.x, cs.bodyColor.y, cs.bodyColor.z, c.yaw, c.isPlayer};
    }

    // Populate standings sorted by position
    for (int i = 0; i < kNumCars; ++i) {
        const auto& c = cars_[i];
        int slot = clampf(c.position - 1, 0, kNumCars - 1);
        StandingRow& row = h.standings[slot];
        std::snprintf(row.name, sizeof(row.name), "%s", c.name);
        row.position = c.position;
        row.carSpecIndex = c.specIndex;
        row.totalTime = c.finished ? c.finishTime : raceTime_;
        row.bestLap = c.bestLapTime;
        row.isPlayer = c.isPlayer;
        row.finished = c.finished;
    }

    return h;
}

AudioState GameEngine::buildAudioState() const {
    const CarState& p = cars_[0];
    AudioState a;
    a.rpmNorm = p.rpmNorm;
    a.throttle = p.throttle;
    a.speedNorm = clampf(std::fabs(p.speed) / 85.0f, 0.0f, 1.0f);
    a.driftIntensity = (phase_ == GamePhase::Racing) ? p.driftIntensity : 0.0f;
    a.curbIntensity = (phase_ == GamePhase::Racing && p.onCurb) ? clampf(std::fabs(p.speed) / 45.0f, 0.0f, 1.0f) : 0.0f;
    a.offTrackIntensity = (phase_ == GamePhase::Racing && p.offTrack) ? clampf(std::fabs(p.speed) / 35.0f, 0.0f, 1.0f) : 0.0f;
    a.boostIntensity = (phase_ == GamePhase::Racing && p.boosting) ? 1.0f : 0.0f;
    a.engineActive = (phase_ == GamePhase::Racing || phase_ == GamePhase::Countdown) ? 1.0f : (phase_ == GamePhase::Menu ? 0.14f : 0.0f);
    a.gear = p.gear;
    a.muted = muted_;
    return a;
}

} // namespace apex

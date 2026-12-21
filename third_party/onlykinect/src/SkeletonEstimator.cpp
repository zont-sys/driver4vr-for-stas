#include "SkeletonEstimator.h"
#include "Trace.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <set>
#include <sstream>

#ifdef ONLYKINECT_TRACE
#include "TraceSettings.inc"
#endif

namespace {
    using Vec3 = SkeletonEstimator::Vec3;
    using JT = Humanoid::JointType;
    using State = Humanoid::TrackingState;
    using Part = HumanoidDetector::BodyPart;
    using PartInfo = HumanoidDetector::BodyPartInfo;
    using Segmented = HumanoidDetector::SegmentedPerson;
    using Source = SkeletonEstimator::Source;

    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kRad = kPi / 180.0f;
    constexpr float kDeg = 180.0f / kPi;

    inline Vec3 Make(float x, float y, float z) { Vec3 v; v.x = x; v.y = y; v.z = z; return v; }
    inline Vec3 Add(const Vec3& a, const Vec3& b) { return Make(a.x + b.x, a.y + b.y, a.z + b.z); }
    inline Vec3 Sub(const Vec3& a, const Vec3& b) { return Make(a.x - b.x, a.y - b.y, a.z - b.z); }
    inline Vec3 Mul(const Vec3& a, float s) { return Make(a.x * s, a.y * s, a.z * s); }
    inline float Dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline float Len(const Vec3& a) { return std::sqrt(Dot(a, a)); }
    inline Vec3 Lerp(const Vec3& a, const Vec3& b, float t) { return Add(a, Mul(Sub(b, a), t)); }
    inline float Lerp(float a, float b, float t) { return a + (b - a) * t; }
    inline Vec3 Norm(const Vec3& a, const Vec3& fallback) {
        const float l = Len(a);
        return l > 1e-6f ? Mul(a, 1.0f / l) : fallback;
    }
    inline Vec3 Cross(const Vec3& a, const Vec3& b) {
        return Make(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    }
    constexpr JT kShoulder[2] = { JT::ShoulderLeft, JT::ShoulderRight };
    constexpr JT kElbow[2] = { JT::ElbowLeft, JT::ElbowRight };
    constexpr JT kWrist[2] = { JT::WristLeft, JT::WristRight };
    constexpr JT kHand[2] = { JT::HandLeft, JT::HandRight };
    constexpr JT kHandTip[2] = { JT::HandTipLeft, JT::HandTipRight };
    constexpr JT kHip[2] = { JT::HipLeft, JT::HipRight };
    constexpr JT kKnee[2] = { JT::KneeLeft, JT::KneeRight };
    constexpr JT kAnkle[2] = { JT::AnkleLeft, JT::AnkleRight };
    constexpr JT kFoot[2] = { JT::FootLeft, JT::FootRight };

    inline size_t Index(JT joint) { return static_cast<size_t>(joint); }

    const PartInfo* Valid(const PartInfo& info) { return info.valid ? &info : nullptr; }
    Vec3 IntoBody(const Vec3& surface, float depthMm) {
        return Add(surface, Mul(Norm(surface, Make(0, 0, 1)), depthMm));
    }
    Vec3 LimitAngle(const Vec3& axis, const Vec3& direction, float maximumDegrees) {
        const float c = std::clamp(Dot(axis, direction), -1.0f, 1.0f);
        const float angle = std::acos(c);
        const float limit = maximumDegrees * kRad;
        if (angle <= limit) return direction;
        const Vec3 perpendicular = Norm(Sub(direction, Mul(axis, c)), direction);
        return Norm(Add(Mul(axis, std::cos(limit)), Mul(perpendicular, std::sin(limit))), axis);
    }
}
struct SkeletonEstimator::PersonState {
    struct Filter {
        bool initialised = false;
        Vec3 position, velocity, acceleration;
        double lastSupported = -1e9;
        int outliers = 0;
        int farRun = 0;
        Vec3 lastFar = { 0, 0, 0 };
        float confidence = 0.0f;
        State state = State::NotTracked;
        bool supported = false;
        Source source = Source::None;
        int supportPoints = 0;
        float supportFraction = 0.0f;
        float residualMm = 0.0f;
        float colourAgreement = -1.0f;
        Vec3 lastMeasured, driftEma;
        float pathEma = 0.0f;
        bool hasLastMeasured = false;
        float noiseMm = 0.0f;
    };
    struct BodyDirection {
        float outward = 0.0f;
        float facing = 0.0f;
        float down = 1.0f;
    };

    struct LimbMemory {
        BodyDirection upper;
        BodyDirection lower;
    };
    struct Rate {
        float outward = 0.0f;
        float facing = 0.0f;
        float down = 0.0f;
    };
    struct LimbTrack {
        BodyDirection goodUpper, goodLower;
        double goodTime = -1e9;
        Vec3 farTipRel = { 0, 0, 0 };
        int farRun = 0;
        Rate rate[2];
        double lastObserved[2] = { -1e9, -1e9 };
        Source source[2] = { Source::Unseen, Source::Unseen };
        bool healthy = false;
    };

    struct SidePair {
        bool optionToward = true;
        int disagree = 0;
        bool previousValid[2] = { false, false };
        Vec3 previousRelative[2];
        double previousTime[2] = { -1e9, -1e9 };
    };

    int id = -1;
    int frames = 0;
    double firstTime = 0.0;
    double lastTime = 0.0;
    double lastSegmentedTime = 0.0;
    float heightMm = 0.0f;
    float yaw = 0.0f;
    float yawRate = 0.0f;
    int lineRunSign = 0, lineRunFrames = 0;
    double lineRunStart = 0.0;
    int lineSigns[3] = { 0, 0, 0 };
    double lineStarts[3] = { 0.0, 0.0, 0.0 };
    int lineConfirmed = 0;
    double cancelledTurnUntil = -1e9;
    double lineLastSigned = -1e9;
    bool flipPrevToward = true;
    double awayStart = -1e9;
    double flipTimes[6] = { -1e9, -1e9, -1e9, -1e9, -1e9, -1e9 };
    double correctionLockUntil = -1e9;
    double lastFaceFlip = -1e9;
    double faceLockUntil = -1e9;
    int faceContradictions = 0;
    float faceFraction = -1.0f;
    float faceBaseline = -1.0f;
    int faceBaselineFrames = 0;
    int faceSeenRun = 0, faceLostRun = 0;
    float awaySeconds = 0.0f;
    float yawConfidence = 0.0f;
    bool mappingToward = true;
    bool turning = false;
    int turnDirection = 0;
    bool inTurn = false;
    float turnStartYaw = 0.0f;
    double lastTurnEnd = -1e9;
    std::vector<TurnEvent> turns;
    int awayVotes = 0;
    int towardVotes = 0;
    bool facingLocked = false;
    float handQuality[2] = { 0.0f, 0.0f };
    SkinModel skin;
    int skinMissed = 0;
    int skinFrame = 0;
    int handMissed[2] = { 1000, 1000 };

    SidePair arms;
    SidePair legs;
    LimbMemory armMemory[2];
    LimbMemory legMemory[2];
    LimbTrack armTrack[2];
    LimbTrack legTrack[2];
    float standingMm = 0.0f;
    int standingLowFrames = 0;
    float armScale = 1.0f;
    std::vector<float> armReach;
    float leanCosEma = 1.0f;
    int standingRisingFrames = 0;
    bool standingFromHead = false;
    int framesSinceFullFit = 1000;
    float fitShare = -1.0f;
    bool plausible = false;
    bool rejected = false;
    int plausibleGoodRun = 0, plausibleBadRun = 0;
    bool torsoFitValid = false;
    float torsoPitch = 0.0f, torsoRoll = 0.0f, torsoOffsetLeft = 0.0f, torsoOffsetFacing = 0.0f;
    float torsoFitFraction = 0.0f;
    float colour[3][3] = {};
    bool colourValid[3] = { false, false, false };
    bool colourHelped = false;
    std::vector<uint8_t> prevClass;
    std::vector<uint16_t> prevZ;
    std::vector<int> prevWritten;

    std::array<Filter, JointCount> filters;
    std::array<Vec3, JointCount> boneDir;
    std::array<bool, JointCount> boneDirValid{};
    std::array<Vec3, JointCount> lastLimited;
    std::array<bool, JointCount> lastLimitedValid{};
    std::array<float, JointCount> lastLimitedStep{};
    std::array<std::deque<std::pair<double, Vec3>>, JointCount> history;
    std::array<Vec3, BoneCount> previousBoneDirection;
    std::array<bool, BoneCount> previousBoneValid;
    std::array<float, BoneCount> boneAngularSpeed;

    Skeleton skeleton;

    PersonState() {
        previousBoneValid.fill(false);
        boneAngularSpeed.fill(0.0f);
    }
};
const std::array<std::pair<Humanoid::JointType, Humanoid::JointType>, SkeletonEstimator::BoneCount>& SkeletonEstimator::Bones() {
    static const std::array<std::pair<JT, JT>, BoneCount> bones = { {
        { JT::SpineBase, JT::SpineMid }, { JT::SpineMid, JT::SpineShoulder },
        { JT::SpineShoulder, JT::Neck }, { JT::Neck, JT::Head },

        { JT::SpineShoulder, JT::ShoulderLeft }, { JT::ShoulderLeft, JT::ElbowLeft },
        { JT::ElbowLeft, JT::WristLeft }, { JT::WristLeft, JT::HandLeft }, { JT::HandLeft, JT::HandTipLeft },

        { JT::SpineShoulder, JT::ShoulderRight }, { JT::ShoulderRight, JT::ElbowRight },
        { JT::ElbowRight, JT::WristRight }, { JT::WristRight, JT::HandRight }, { JT::HandRight, JT::HandTipRight },

        { JT::SpineBase, JT::HipLeft }, { JT::HipLeft, JT::KneeLeft },
        { JT::KneeLeft, JT::AnkleLeft }, { JT::AnkleLeft, JT::FootLeft },

        { JT::SpineBase, JT::HipRight }, { JT::HipRight, JT::KneeRight },
        { JT::KneeRight, JT::AnkleRight }, { JT::AnkleRight, JT::FootRight },
    } };
    return bones;
}

void SkeletonEstimator::SwapSides(PersonState& st, bool continuity) {
    static const JT pairs[][2] = {
        { JT::ShoulderLeft, JT::ShoulderRight }, { JT::ElbowLeft, JT::ElbowRight }, { JT::WristLeft, JT::WristRight }, { JT::HandLeft, JT::HandRight },
        { JT::HandTipLeft, JT::HandTipRight }, { JT::ThumbLeft, JT::ThumbRight }, { JT::HipLeft, JT::HipRight }, { JT::KneeLeft, JT::KneeRight },
        { JT::AnkleLeft, JT::AnkleRight }, { JT::FootLeft, JT::FootRight } };
    JT mirror[JointCount];
    for (size_t i = 0; i < JointCount; ++i) mirror[i] = static_cast<JT>(i);
    for (const auto& pair : pairs) {
        const size_t a = static_cast<size_t>(Index(pair[0])), b = static_cast<size_t>(Index(pair[1]));
        mirror[a] = pair[1];
        mirror[b] = pair[0];
        std::swap(st.filters[a], st.filters[b]);
        std::swap(st.history[a], st.history[b]);
        std::swap(st.skeleton.joints[a], st.skeleton.joints[b]);
    }
    const auto& bones = Bones();
    for (size_t b = 0; b < bones.size(); ++b) {
        for (size_t c = b + 1; c < bones.size(); ++c) {
            if (bones[c].first == mirror[static_cast<size_t>(Index(bones[b].first))] && bones[c].second == mirror[static_cast<size_t>(Index(bones[b].second))] && bones[c] != bones[b]) {
                std::swap(st.previousBoneDirection[b], st.previousBoneDirection[c]);
                std::swap(st.previousBoneValid[b], st.previousBoneValid[c]);
                std::swap(st.boneAngularSpeed[b], st.boneAngularSpeed[c]);
            }
        }
    }
    auto flipMemory = [](PersonState::LimbMemory& m) { m.upper.facing = -m.upper.facing; m.lower.facing = -m.lower.facing; };
    std::swap(st.armMemory[0], st.armMemory[1]);
    std::swap(st.legMemory[0], st.legMemory[1]);
    for (int side = 0; side < 2; ++side) { flipMemory(st.armMemory[side]); flipMemory(st.legMemory[side]); }
    std::swap(st.armTrack[0], st.armTrack[1]);
    std::swap(st.legTrack[0], st.legTrack[1]);
    for (int side = 0; side < 2; ++side) {
        for (int bone = 0; bone < 2; ++bone) { st.armTrack[side].rate[bone].facing = -st.armTrack[side].rate[bone].facing; st.legTrack[side].rate[bone].facing = -st.legTrack[side].rate[bone].facing; }
    }
    for (PersonState::SidePair* pair : { &st.arms, &st.legs }) {
        if (continuity) {
            std::swap(pair->previousValid[0], pair->previousValid[1]);
            std::swap(pair->previousRelative[0], pair->previousRelative[1]);
            std::swap(pair->previousTime[0], pair->previousTime[1]);
        }
        pair->disagree = 0;
    }
    std::swap(st.handQuality[0], st.handQuality[1]);
    std::swap(st.handMissed[0], st.handMissed[1]);
    std::swap(st.skeleton.leftHand, st.skeleton.rightHand);
}

bool SkeletonEstimator::IsEstimated(JointType joint) {
    return joint != JT::ThumbLeft && joint != JT::ThumbRight && joint != JT::Count;
}

const char* SkeletonEstimator::JointName(JointType joint) {
    switch (joint) {
        case JT::SpineBase: return "SpineBase";
        case JT::SpineMid: return "SpineMid";
        case JT::Neck: return "Neck";
        case JT::Head: return "Head";
        case JT::ShoulderLeft: return "ShoulderLeft";
        case JT::ElbowLeft: return "ElbowLeft";
        case JT::WristLeft: return "WristLeft";
        case JT::HandLeft: return "HandLeft";
        case JT::ShoulderRight: return "ShoulderRight";
        case JT::ElbowRight: return "ElbowRight";
        case JT::WristRight: return "WristRight";
        case JT::HandRight: return "HandRight";
        case JT::HipLeft: return "HipLeft";
        case JT::KneeLeft: return "KneeLeft";
        case JT::AnkleLeft: return "AnkleLeft";
        case JT::FootLeft: return "FootLeft";
        case JT::HipRight: return "HipRight";
        case JT::KneeRight: return "KneeRight";
        case JT::AnkleRight: return "AnkleRight";
        case JT::FootRight: return "FootRight";
        case JT::SpineShoulder: return "SpineShoulder";
        case JT::HandTipLeft: return "HandTipLeft";
        case JT::ThumbLeft: return "ThumbLeft";
        case JT::HandTipRight: return "HandTipRight";
        case JT::ThumbRight: return "ThumbRight";
        default: return "?";
    }
}

Vector3 SkeletonEstimator::ToSdkMeters(const Vec3& cameraMm) {
    Vector3 v;
    v.x = cameraMm.x / 1000.0f;
    v.y = -cameraMm.y / 1000.0f;
    v.z = cameraMm.z / 1000.0f;
    return v;
}

SkeletonEstimator::SkeletonEstimator() = default;
SkeletonEstimator::~SkeletonEstimator() = default;

void SkeletonEstimator::Reset() {
    states.clear();
    skeletons.clear();
}

const SkeletonEstimator::Skeleton* SkeletonEstimator::Find(int personId) const {
    for (const Skeleton& skeleton : skeletons) {
        if (skeleton.id == personId) return &skeleton;
    }
    return nullptr;
}

std::vector<std::pair<double, SkeletonEstimator::Vec3>> SkeletonEstimator::GetJointHistory(int personId, JointType joint) const {
    const auto found = states.find(personId);
    if (found == states.end() || joint == JT::Count) return {};
    const auto& samples = found->second->history[Index(joint)];
    return std::vector<std::pair<double, Vec3>>(samples.begin(), samples.end());
}
namespace {
    struct ShoulderLineModel {
        float plateauDegrees = 42.0f;
        float riseDegrees = 28.0f;

        float Rise(float magnitude) const {
            return plateauDegrees * (1.0f - std::exp(-magnitude / riseDegrees));
        }
        float Expected(float degrees) const {
            float wrapped = std::fmod(degrees, 360.0f);
            if (wrapped > 180.0f) wrapped -= 360.0f;
            if (wrapped <= -180.0f) wrapped += 360.0f;
            const float sign = wrapped < 0.0f ? -1.0f : 1.0f;
            const float magnitude = std::fabs(wrapped);
            if (magnitude <= 90.0f) return sign * Rise(magnitude);
            return -sign * Rise(180.0f - magnitude);
        }
    };

    const ShoulderLineModel& TorsoModel() {
        static const ShoulderLineModel model;
        return model;
    }

    float WrapLine(float degrees) {
        float wrapped = std::fmod(degrees + 90.0f, 180.0f);
        if (wrapped < 0.0f) wrapped += 180.0f;
        return wrapped - 90.0f;
    }

    void UpdateYaw(const SkeletonEstimator::Settings& cfg, SkeletonEstimator::PersonState& st,
                   const Segmented& sp, double t, float dt, TraceJson* tj = nullptr) {
        const bool measured = sp.shoulderLineConfidence >= cfg.minimumYawConfidence;
        st.yawConfidence = Lerp(st.yawConfidence, measured ? sp.shoulderLineConfidence : 0.0f, 0.3f);
        const float predicted = st.yaw + st.yawRate * dt * cfg.yawMomentum;
        float newYaw = predicted;
#ifdef ONLYKINECT_TRACE
        float traceBest = predicted, traceBestCost = 0.0f, traceCostAtPredicted = 0.0f, traceGain = 0.0f, traceTerms[4] = { 0, 0, 0, 0 };
        const float traceYawBefore = st.yaw, traceRateBefore = st.yawRate;
#endif

        if (measured) {
            const ShoulderLineModel& model = TorsoModel();
            float best = predicted;
            float bestCost = 1e30f;
            auto expectedConfidence = [](float degrees) { return std::fabs(std::cos(degrees * kRad)) > 0.3f ? 0.9f : 0.45f; };
            auto costOf = [&](float candidate) {
                const float mismatch = WrapLine(model.Expected(candidate) - sp.shoulderLineDegrees) / 25.0f;
                const float confidenceMismatch = (expectedConfidence(candidate) - sp.shoulderLineConfidence) / 0.35f;
                const float travel = (candidate - predicted) / (55.0f * (st.turning ? cfg.yawTurningTravelScale : 1.0f));
                const float branch = (std::cos(candidate * kRad) > 0.0f) == st.mappingToward ? 0.0f : 0.8f;
                return mismatch * mismatch + 0.6f * confidenceMismatch * confidenceMismatch + travel * travel + branch;
            };
            for (float candidate = predicted - 100.0f; candidate <= predicted + 100.0f; candidate += 2.0f) {
                const float cost = costOf(candidate);
                if (cost < bestCost) { bestCost = cost; best = candidate; }
            }
            float gain = cfg.yawGain * std::min(1.0f, sp.shoulderLineConfidence / 0.5f) * 1.4f;
            if (costOf(predicted) - bestCost > 3.0f && sp.shoulderLineConfidence >= 0.7f) gain = std::max(gain, 0.6f);
            if (st.turning && cfg.yawTurningGain > 0.0f) gain = std::max(gain, cfg.yawTurningGain);
            newYaw = predicted + (best - predicted) * std::min(1.0f, gain);
#ifdef ONLYKINECT_TRACE
            traceBest = best; traceBestCost = bestCost; traceCostAtPredicted = costOf(predicted); traceGain = gain;
            traceTerms[0] = WrapLine(model.Expected(best) - sp.shoulderLineDegrees) / 25.0f;
            traceTerms[1] = (expectedConfidence(best) - sp.shoulderLineConfidence) / 0.35f;
            traceTerms[2] = (best - predicted) / 55.0f;
            traceTerms[3] = (std::cos(best * kRad) > 0.0f) == st.mappingToward ? 0.0f : 0.8f;
#endif
        } else {
            st.yawRate *= 0.72f;
        }

        const float change = newYaw - st.yaw;
        if (measured) st.yawRate = Lerp(st.yawRate, change / dt, 0.25f);
        if (cfg.yawRateClampDegPerSec > 0.0f) st.yawRate = std::clamp(st.yawRate, -cfg.yawRateClampDegPerSec, cfg.yawRateClampDegPerSec);
        st.yaw = newYaw;
        const float c = std::cos(st.yaw * kRad);
        if (c > 0.25f) st.mappingToward = true;
        else if (c < -0.25f) st.mappingToward = false;
        if (st.mappingToward != st.flipPrevToward) {
            st.flipPrevToward = st.mappingToward;
            for (int i = 0; i < 5; ++i) st.flipTimes[i] = st.flipTimes[i + 1]; st.flipTimes[5] = t;
            if (!st.mappingToward) {
                st.awayStart = t;
                if (t - st.lastFaceFlip > 20.0) st.faceContradictions = 0;
                if (t - st.lastFaceFlip < cfg.faceUndoneSeconds && std::fabs(st.yawRate) < cfg.turningRateDegPerSec) {
                    ++st.faceContradictions;
                    st.faceLockUntil = t + std::min(30.0f, 3.0f * static_cast<float>(1 << std::min(st.faceContradictions - 1, 4)));
                }
            }
            if (t - st.flipTimes[0] <= cfg.flipStormSeconds) st.correctionLockUntil = t + cfg.flipStormLockSeconds;
        }
        st.turning = std::fabs(st.yawRate) > cfg.turningRateDegPerSec;
        st.turnDirection = st.turning ? (st.yawRate > 0.0f ? 1 : -1) : 0;
        if (st.turning && !st.inTurn) { st.inTurn = true; st.turnStartYaw = st.yaw - change; }
        if (!st.turning && st.inTurn) {
            st.inTurn = false;
            const float turned = st.yaw - st.turnStartYaw;
            if (std::fabs(turned) >= cfg.turnRecordedDegrees) {
                st.turns.push_back({ t, turned, false });
                if (st.turns.size() > 8) st.turns.erase(st.turns.begin());
                st.lastTurnEnd = t;
            }
        }
        if (std::fabs(st.yaw) > 60.0f) st.facingLocked = true;
        if (cfg.cancelledTurnWindowSeconds > 0.0f && measured) {
            const float line = sp.shoulderLineDegrees;
            const int sign = std::fabs(line) > cfg.cancelledTurnMinLineDegrees ? (line > 0.0f ? 1 : -1) : 0;
            if (sign != 0 && t - st.lineLastSigned > 0.35) { st.lineConfirmed = 0; st.lineRunSign = 0; st.lineRunFrames = 0; }
            if (sign != 0) {
                st.lineLastSigned = t;
                if (sign == st.lineRunSign) ++st.lineRunFrames;
                else { st.lineRunSign = sign; st.lineRunFrames = 1; st.lineRunStart = t; }
                if (st.lineRunFrames >= cfg.cancelledTurnMinRunFrames && (st.lineConfirmed == 0 || st.lineSigns[2] != sign)) {
                    st.lineSigns[0] = st.lineSigns[1]; st.lineStarts[0] = st.lineStarts[1];
                    st.lineSigns[1] = st.lineSigns[2]; st.lineStarts[1] = st.lineStarts[2];
                    st.lineSigns[2] = sign; st.lineStarts[2] = st.lineRunStart;
                    if (st.lineConfirmed < 3) ++st.lineConfirmed;
                    if (st.lineConfirmed >= 3 && st.lineSigns[0] == sign && st.lineSigns[1] == -sign && t - st.lineStarts[0] <= cfg.cancelledTurnWindowSeconds) {
                        st.cancelledTurnUntil = t + 0.8;
                        st.lineConfirmed = 0;
                    }
                }
            }
        }
        if (cfg.cancelledTurnWindowSeconds > 0.0f && t <= st.cancelledTurnUntil && !st.mappingToward && t >= st.correctionLockUntil && t - st.awayStart <= 2.5) {
            st.yaw += st.yaw > 0.0f ? -180.0f : 180.0f;
            st.yawRate = 0.0f;
            st.awaySeconds = 0.0f;
            st.mappingToward = true;
            st.inTurn = false;
            st.cancelledTurnUntil = -1e9;
        }
        if (cfg.awayRevertSeconds > 0.0f) {
            if (!st.mappingToward && !st.turning) st.awaySeconds += dt;
            else if (st.mappingToward) st.awaySeconds = 0.0f;
            if (st.awaySeconds >= cfg.awayRevertSeconds) {
                st.yaw += st.yaw > 0.0f ? -180.0f : 180.0f;
                st.yawRate = 0.0f;
                st.awaySeconds = 0.0f;
                st.mappingToward = true;
                st.inTurn = false;
            }
        }
#ifdef ONLYKINECT_TRACE
        if (tj) {
            tj->BeginObject("yaw");
            tj->Num("measuredLineDeg", sp.shoulderLineDegrees); tj->Num("measuredConfidence", sp.shoulderLineConfidence, 3); tj->Bool("measuredUsed", measured);
            tj->Num("yawBefore", traceYawBefore); tj->Num("rateBefore", traceRateBefore); tj->Num("predicted", predicted);
            if (measured) {
                tj->Num("bestCandidate", traceBest); tj->Num("bestCost", traceBestCost, 3); tj->Num("costAtPredicted", traceCostAtPredicted, 3); tj->Num("gain", traceGain, 3);
                tj->Floats("bestTerms[mismatch,confMismatch,travel,branch]", traceTerms, 4, 3);
                tj->Num("expectedLineAtBest", TorsoModel().Expected(traceBest));
            }
            tj->Num("yawAfter", st.yaw); tj->Num("rateAfter", st.yawRate); tj->Bool("mappingToward", st.mappingToward); tj->Bool("turning", st.turning); tj->Bool("facingLocked", st.facingLocked);
            tj->Num("faceFraction", st.faceFraction, 3); tj->Num("faceBaseline", st.faceBaseline, 3);
            tj->EndObject();
        }
#endif
    }

#ifdef ONLYKINECT_TRACE
    struct TraceScope {
        TraceJson* json;
        bool array;
        TraceScope(TraceJson* j, const char* key, bool isArray = false) : json(j), array(isArray) { if (json) { if (array) json->BeginArray(key); else json->BeginObject(key); } }
        ~TraceScope() { if (json) { if (array) json->EndArray(); else json->EndObject(); } }
    };
#endif

    struct Limb {
        const PartInfo* upper = nullptr;
        const PartInfo* lower = nullptr;
        bool valid = false;
        Vec3 relative;
    };

    struct SideResult {
        const PartInfo* upper[2] = { nullptr, nullptr };
        const PartInfo* lower[2] = { nullptr, nullptr };
        bool any = false;
    };
    SideResult AssignSides(const SkeletonEstimator::Settings& cfg, SkeletonEstimator::PersonState& st,
                           SkeletonEstimator::PersonState::SidePair& pair, const PartInfo* imageUpper[2],
                           const PartInfo* imageLower[2], const Vec3& torsoCentroid, bool facingSure, double t, TraceJson* tj = nullptr, const char* traceName = "") {
        Limb image[2];
        for (int side = 0; side < 2; ++side) {
            image[side].upper = imageUpper[side];
            image[side].lower = imageLower[side];
            float weight = 0.0f;
            Vec3 sum = Make(0, 0, 0);
            for (const PartInfo* part : { imageUpper[side], imageLower[side] }) {
                if (part == nullptr) continue;
                sum = Add(sum, Mul(part->centroid, static_cast<float>(part->pointCount)));
                weight += static_cast<float>(part->pointCount);
            }
            if (weight > 0.0f) {
                image[side].valid = true;
                image[side].relative = Sub(Mul(sum, 1.0f / weight), torsoCentroid);
            }
        }
        float costToward = 0.0f;
        float costAway = 0.0f;
        for (int side = 0; side < 2; ++side) {
            if (!image[side].valid) continue;
            const int ifToward = side == 1 ? 0 : 1;
            const int ifAway = side == 0 ? 0 : 1;
            if (pair.previousValid[ifToward] && t - pair.previousTime[ifToward] < 0.5) {
                costToward += Len(Sub(image[side].relative, pair.previousRelative[ifToward])) / 1000.0f;
            }
            if (pair.previousValid[ifAway] && t - pair.previousTime[ifAway] < 0.5) {
                costAway += Len(Sub(image[side].relative, pair.previousRelative[ifAway])) / 1000.0f;
            }
        }
        if (st.turning || !facingSure) {
            pair.optionToward = st.mappingToward;
            pair.disagree = 0;
        } else {
            const float prior = cfg.continuityPriorMeters;
            const float totalToward = costToward + (st.mappingToward ? 0.0f : prior);
            const float totalAway = costAway + (st.mappingToward ? prior : 0.0f);
            const float hysteresis = 0.04f;
            if (pair.optionToward) {
                if (totalAway + hysteresis < totalToward) pair.optionToward = false;
            } else {
                if (totalToward + hysteresis < totalAway) pair.optionToward = true;
            }
            pair.disagree = (pair.optionToward != st.mappingToward) ? pair.disagree + 1 : 0;
        }

#ifdef ONLYKINECT_TRACE
        if (tj) {
            tj->BeginObject(traceName);
            tj->Bool("imageValid0", image[0].valid); tj->Bool("imageValid1", image[1].valid);
            if (image[0].valid) tj->Vec("imageRelative0", image[0].relative); if (image[1].valid) tj->Vec("imageRelative1", image[1].relative);
            for (int person = 0; person < 2; ++person) {
                const char* names[2] = { "memoryLabelLeft", "memoryLabelRight" };
                tj->BeginObject(names[person]); tj->Bool("valid", pair.previousValid[person]); tj->Num("ageSeconds", t - pair.previousTime[person], 3); tj->Vec("relative", pair.previousRelative[person]); tj->EndObject();
            }
            tj->Num("costToward", costToward, 3); tj->Num("costAway", costAway, 3); tj->Num("prior", cfg.continuityPriorMeters, 3);
            tj->Bool("mappingToward", st.mappingToward); tj->Bool("turningOrNotSure", st.turning || !facingSure); tj->Bool("optionToward", pair.optionToward); tj->Int("disagreeFrames", pair.disagree);
            tj->EndObject();
        }
#endif
        SideResult result;
        for (int side = 0; side < 2; ++side) {
            if (!image[side].valid) continue;
            const int person = pair.optionToward ? (side == 1 ? 0 : 1) : (side == 0 ? 0 : 1);
            result.upper[person] = image[side].upper;
            result.lower[person] = image[side].lower;
            result.any = true;

            pair.previousRelative[person] = pair.previousValid[person] && t - pair.previousTime[person] < 0.5
                ? Lerp(pair.previousRelative[person], image[side].relative, 0.5f)
                : image[side].relative;
            pair.previousValid[person] = true;
            pair.previousTime[person] = t;
        }
        return result;
    }
    struct Basis {
        Vec3 left;
        Vec3 facing;
        Vec3 up;
        Vec3 down;
    };

    SkeletonEstimator::PersonState::BodyDirection ToBody(const Vec3& direction, const Vec3& outward, const Basis& basis) {
        SkeletonEstimator::PersonState::BodyDirection body;
        body.outward = Dot(direction, outward);
        body.facing = Dot(direction, basis.facing);
        body.down = Dot(direction, basis.down);
        return body;
    }

    Vec3 FromBody(const SkeletonEstimator::PersonState::BodyDirection& body, const Vec3& outward, const Basis& basis) {
        return Norm(Add(Add(Mul(outward, body.outward), Mul(basis.facing, body.facing)), Mul(basis.down, body.down)), basis.down);
    }
    void Relax(SkeletonEstimator::PersonState::BodyDirection& body, float amount) {
        body.outward = Lerp(body.outward, 0.0f, amount);
        body.facing = Lerp(body.facing, 0.0f, amount);
        body.down = Lerp(body.down, 1.0f, amount);
        const float l = std::sqrt(body.outward * body.outward + body.facing * body.facing + body.down * body.down);
        if (l > 1e-6f) { body.outward /= l; body.facing /= l; body.down /= l; }
    }
    Vec3 ClampSwing(const Vec3& direction, const Vec3& outward, const Basis& basis, Humanoid::JointType joint,
                    bool apply, float toleranceDegrees) {
        if (!apply) return direction;
        const Humanoid::JointConstraint& limits = Humanoid::JointConstraintFor(joint);
        const bool useSagittal = true;
        float cd = Dot(direction, basis.down);
        float cf = Dot(direction, basis.facing);
        float co = Dot(direction, outward);

        if (useSagittal) {
            const float radius = std::sqrt(cd * cd + cf * cf);
            float angle = std::atan2(cf, cd) * kDeg;
            if (angle < limits.flexExt.minDegrees - toleranceDegrees && angle + 360.0f <= limits.flexExt.maxDegrees + toleranceDegrees) angle += 360.0f;
            else if (angle > limits.flexExt.maxDegrees + toleranceDegrees && angle - 360.0f >= limits.flexExt.minDegrees - toleranceDegrees) angle -= 360.0f;
            const float clamped = std::clamp(angle, limits.flexExt.minDegrees - toleranceDegrees, limits.flexExt.maxDegrees + toleranceDegrees);
            if (clamped != angle) {
                cd = radius * std::cos(clamped * kRad);
                cf = radius * std::sin(clamped * kRad);
            }
        }
        {
            const float radius = std::sqrt(cd * cd + co * co);
            float angle = std::atan2(co, cd) * kDeg;
            if (angle < limits.abdAdd.minDegrees - toleranceDegrees && angle + 360.0f <= limits.abdAdd.maxDegrees + toleranceDegrees) angle += 360.0f;
            else if (angle > limits.abdAdd.maxDegrees + toleranceDegrees && angle - 360.0f >= limits.abdAdd.minDegrees - toleranceDegrees) angle -= 360.0f;
            const float clamped = std::clamp(angle, limits.abdAdd.minDegrees - toleranceDegrees, limits.abdAdd.maxDegrees + toleranceDegrees);
            if (clamped != angle) {
                cd = radius * std::cos(clamped * kRad);
                co = radius * std::sin(clamped * kRad);
            }
        }
        return Norm(Add(Add(Mul(basis.down, cd), Mul(basis.facing, cf)), Mul(outward, co)), direction);
    }

    struct JointInput {
        Vec3 position;
        bool have = false;
        bool supported = false;
        float quality = 0.0f;
        Source source = Source::None;
        int supportPoints = 0;
        float supportFraction = 0.0f;
        float residualMm = 0.0f;
        float colourAgreement = -1.0f;
        float holdSeconds = 1.0f;
        float decayPerSecond = 1.0f;
        bool root = false;
    };

    void FilterJoint(const SkeletonEstimator::Settings& cfg, SkeletonEstimator::PersonState::Filter& f,
                     const JointInput& in, double t, float dt, float noise = 1.0f, TraceJson* tj = nullptr, int jointIndex = -1) {
#ifdef ONLYKINECT_TRACE
        struct FilterTrace {
            const char* outcome = "no measurement: position follows the motion model";
            Vec3 before = Make(0, 0, 0), predicted = Make(0, 0, 0), residual = Make(0, 0, 0), after = Make(0, 0, 0);
            float residualLen = 0, band = 0, noiseMm = 0, persistence = 0, movingFactor = 0, residualFactor = 0, motion = 0, stillGain = 0, alpha = 0, base = 0, gate = 0;
            bool far = false, lowToHigh = false, confidenceDropped = false, ran = false;
            int outliersNeeded = 0, outliersAfter = 0;
            float confBefore = 0;
        } ft;
        struct FilterTraceEmit {
            TraceJson* json; int joint; FilterTrace& ft; const SkeletonEstimator::PersonState::Filter& f; const JointInput& in;
            ~FilterTraceEmit() {
                if (!json) return;
                static const char* sourceNames[] = { "None", "Measured", "Occluded", "Contradicted", "Unseen", "Predicted", "Body" };
                static const char* stateNames[] = { "NotTracked", "Inferred", "Tracked" };
                json->BeginObject();
                json->Int("joint", joint); json->Str("outcome", ft.outcome);
                json->BeginObject("input"); json->Bool("have", in.have); json->Vec("measured", in.position); json->Bool("supported", in.supported); json->Num("quality", in.quality, 3);
                json->Str("source", sourceNames[std::min(6, static_cast<int>(in.source))]); json->Int("supportPoints", in.supportPoints); json->Num("supportFraction", in.supportFraction, 3); json->Num("residualMm", in.residualMm, 1);
                json->Num("holdSeconds", in.holdSeconds, 2); json->Num("decayPerSecond", in.decayPerSecond, 2); json->EndObject();
                if (ft.ran) {
                    json->BeginObject("filter"); json->Vec("before", ft.before); json->Vec("predicted[before + velocity * dt * 0.8]", ft.predicted); json->Vec("residual[measured - predicted]", ft.residual); json->Num("residualLen", ft.residualLen, 1);
                    json->Num("noiseMm", ft.noiseMm, 1); json->Num("band", ft.band, 1); json->Num("persistence", ft.persistence, 3); json->Num("movingFactor", ft.movingFactor, 3); json->Num("residualFactor", ft.residualFactor, 3);
                    json->Num("motion", ft.motion, 3); json->Num("stillGain", ft.stillGain, 3); json->Num("baseAlpha", ft.base, 3); json->Num("alpha", ft.alpha, 3); json->Num("outlierGateMm", ft.gate, 1);
                    json->Bool("farFromPrediction", ft.far); json->Bool("lowToHighConfidence", ft.lowToHigh); json->Bool("confidenceDropped", ft.confidenceDropped);
                    json->Int("outliersNeeded", ft.outliersNeeded); json->Int("outliersCounted", ft.outliersAfter); json->EndObject();
                }
                json->Vec("output", f.position); json->Vec("velocity", f.velocity, 0); json->Str("state", stateNames[std::min(2, static_cast<int>(f.state))]); json->Num("confidence", f.confidence, 3);
                json->Num("movedMm", ft.ran ? Len(Sub(f.position, ft.before)) : 0.0f, 1);
                json->EndObject();
            }
        } filterTraceEmit{ tj, jointIndex, ft, f, in };
        ft.before = f.position; ft.confBefore = f.confidence;
#endif
        const bool haveMeasurement = in.have;
        const Vec3& measured = in.position;
        const bool supported = in.supported;
        if (!f.initialised) {
            if (!haveMeasurement) return;
            f.initialised = true;
            f.position = measured;
            f.velocity = Make(0, 0, 0);
            f.acceleration = Make(0, 0, 0);
            f.lastSupported = supported ? t : -1e9;
            f.state = supported ? State::Tracked : State::Inferred;
            f.confidence = in.quality;
            f.supported = supported;
            f.source = in.source;
            f.supportPoints = in.supportPoints;
            f.supportFraction = in.supportFraction;
            f.residualMm = in.residualMm;
            f.colourAgreement = in.colourAgreement;
            TRACE_LOCAL(ft.outcome = "first measurement: filter initialised at the measured position");
            return;
        }

        const Vec3 predicted = Add(f.position, Mul(f.velocity, dt * 0.8f));
        TRACE_LOCAL(ft.ran = true; ft.predicted = predicted);
        Vec3 newPosition = predicted;
        bool accepted = false;

        if (haveMeasurement) {
            const float base = in.root ? cfg.alphaRoot : (supported ? cfg.alphaSupported : cfg.alphaDerived);
            const Vec3 residual = Sub(measured, predicted);
            const float noisy = std::max(1.0f, noise);
            if (f.noiseMm <= 0.0f) f.noiseMm = cfg.stillResidualMm * noisy;
            const float residualLen = Len(residual);
            f.noiseMm += 0.02f * (std::min(residualLen, 3.0f * f.noiseMm) - f.noiseMm);
            f.noiseMm = std::max(f.noiseMm, cfg.stillResidualMm * 0.6f * noisy);
            const float band = std::max(cfg.stillResidualMm * noisy, 1.5f * f.noiseMm);
            if (f.hasLastMeasured) {
                const Vec3 step = Sub(measured, f.lastMeasured);
                f.driftEma = Lerp(f.driftEma, step, 0.4f);
                f.pathEma += 0.4f * (Len(step) - f.pathEma);
            }
            f.lastMeasured = measured;
            f.hasLastMeasured = true;
            const float netMm = Len(f.driftEma);
            const float persistence = netMm / std::max(f.pathEma, 1.0f);
            const float movingFactor = std::clamp((persistence - 0.35f) / 0.35f, 0.0f, 1.0f) * std::clamp((netMm - 0.25f * band) / (0.5f * band), 0.0f, 1.0f);
            const float fastFactor = std::clamp((Len(f.velocity) - cfg.fastSpeedMmPerSec) / std::max(1.0f, cfg.fastSpeedRangeMmPerSec), 0.0f, 1.0f);
            const float residualFactor = std::clamp((residualLen - 1.8f * band) / std::max(1.0f, 1.5f * band), 0.0f, 1.0f);
            const float motion = std::max(movingFactor, residualFactor);
            const float stillGain = cfg.stillGain / std::sqrt(noisy);
            const float alpha = std::min(base * (0.75f + 0.25f * std::clamp(in.quality, 0.0f, 1.0f)) * (stillGain + (1.0f - stillGain) * motion) * (1.0f + cfg.movingGainBoost * movingFactor + cfg.fastGainBoost * fastFactor), std::max(0.95f, base));
            const float gate = cfg.outlierGateMm + 2.0f * Len(f.velocity) * dt;
            const bool farFromPrediction = Len(residual) > gate;
            TRACE_LOCAL(ft.residual = residual; ft.residualLen = residualLen; ft.band = band; ft.noiseMm = f.noiseMm; ft.persistence = persistence; ft.movingFactor = movingFactor; ft.residualFactor = residualFactor; ft.motion = motion;
                        ft.stillGain = stillGain; ft.alpha = alpha; ft.base = base; ft.gate = gate; ft.far = farFromPrediction);
            const bool lowToHigh = farFromPrediction && supported && f.confidence < cfg.jumpLowConfidence && in.quality >= cfg.jumpHighConfidence;
            const bool confidenceDropped = farFromPrediction && (!supported || in.quality < f.confidence - cfg.jumpConfidenceDrop);
            const int outliersNeeded = confidenceDropped ? cfg.outliersBeforeAccepting * cfg.lowConfidenceOutlierFactor : cfg.outliersBeforeAccepting;
            if (farFromPrediction) {
                f.farRun = (f.farRun > 0 && Len(Sub(measured, f.lastFar)) <= cfg.farConsistencyMm) ? f.farRun + 1 : 1;
                f.lastFar = measured;
            } else {
                f.farRun = 0;
            }
            const bool catchUp = cfg.smoothCatchUp && farFromPrediction && supported && !confidenceDropped && f.farRun >= cfg.catchUpFrames;
            TRACE_LOCAL(ft.lowToHigh = lowToHigh; ft.confidenceDropped = confidenceDropped; ft.outliersNeeded = outliersNeeded);
            if (!farFromPrediction) {
                f.outliers = 0;
                accepted = true;
                newPosition = Add(predicted, Mul(residual, alpha));
                TRACE_LOCAL(ft.outcome = "accepted: moved towards the measurement by alpha");
            } else if (catchUp) {
                f.outliers = 0;
                accepted = true;
                newPosition = Add(predicted, Mul(residual, cfg.catchUpGain));
                TRACE_LOCAL(ft.outcome = "CATCH-UP: far measurement repeated in the same place, gliding towards it");
            } else if (lowToHigh || ++f.outliers >= outliersNeeded) {
                TRACE_LOCAL(ft.outcome = lowToHigh ? "SNAP: measurement far away but the joint was a guess and is now seen" : "SNAP: far measurement repeated often enough, taken as it is");
                f.outliers = 0;
                accepted = true;
                newPosition = measured;
                f.velocity = Make(0, 0, 0);
            } else {
                TRACE_LOCAL(ft.outcome = "HELD: measurement far from the prediction, ignored until it repeats");
            }
            TRACE_LOCAL(ft.outliersAfter = f.outliers);
        }

        const Vec3 observedVelocity = Mul(Sub(newPosition, f.position), 1.0f / dt);
        const Vec3 oldVelocity = f.velocity;
        f.velocity = Lerp(f.velocity, observedVelocity, cfg.velocitySmoothing);
        const float speed = Len(f.velocity);
        if (speed > 12000.0f) f.velocity = Mul(f.velocity, 12000.0f / speed);

        const Vec3 observedAcceleration = Mul(Sub(f.velocity, oldVelocity), 1.0f / dt);
        f.acceleration = Lerp(f.acceleration, observedAcceleration, cfg.accelerationSmoothing);
        const float accel = Len(f.acceleration);
        if (accel > 100000.0f) f.acceleration = Mul(f.acceleration, 100000.0f / accel);

        f.position = newPosition;

        f.supported = supported && accepted;
        f.source = in.source;
        f.supportPoints = in.supportPoints;
        f.supportFraction = in.supportFraction;
        f.residualMm = in.residualMm;
        f.colourAgreement = in.colourAgreement;
        if (f.supported) {
            f.lastSupported = t;
            f.state = State::Tracked;
            f.confidence = Lerp(f.confidence, in.quality, 0.5f);
        } else if (t - f.lastSupported <= in.holdSeconds) {
            f.state = State::Inferred;
            const float floorValue = in.source == Source::Occluded ? cfg.occludedConfidenceFloor : 0.0f;
            f.confidence = std::max(floorValue, std::min(f.confidence * std::exp(-dt * in.decayPerSecond), 0.65f));
            if (f.source == Source::Measured) f.source = Source::Unseen;
        } else {
            f.state = State::NotTracked;
            f.confidence = 0.0f;
        }
    }
}
namespace {
    struct Cam {
        float fx = 1.0f, fy = 1.0f, cx = 0.0f, cy = 0.0f;
        int w = 0, h = 0;
    };

    Cam MakeCam(const DepthFrame& frame) {
        Cam cam;
        cam.w = frame.width;
        cam.h = frame.height;
        if (frame.fx > 0.0f && frame.fy > 0.0f) {
            cam.fx = frame.fx; cam.fy = frame.fy;
            cam.cx = frame.cx > 0.0f ? frame.cx : (frame.width - 1) * 0.5f;
            cam.cy = frame.cy > 0.0f ? frame.cy : (frame.height - 1) * 0.5f;
        } else {
            const float hf = (frame.isKinectV2 ? 70.0f : 57.0f) * kRad;
            const float vf = (frame.isKinectV2 ? 60.0f : 43.5f) * kRad;
            cam.cx = (frame.width - 1) * 0.5f;
            cam.cy = (frame.height - 1) * 0.5f;
            cam.fx = 0.5f * frame.width / std::tan(hf * 0.5f);
            cam.fy = 0.5f * frame.height / std::tan(vf * 0.5f);
        }
        return cam;
    }
    constexpr int kNone = -1;
    constexpr int kHeadClass = -2;
    constexpr int kTorsoClass = 0;
    inline int ArmClass(int side) { return 1 + side; }
    inline int LegClass(int side) { return 3 + side; }
    constexpr int kClassCount = 5;

    struct CloudPoint {
        Vec3 pos;
        int px = 0, py = 0;
        uint8_t label = 0;
        bool hasColour = false;
        float rgb[3] = { 0, 0, 0 };
        int cls = kNone;
        float bestCost = 0.0f;
        float secondCost = 0.0f;
        int secondCls = kNone;
        bool recovered = false;
    };

    inline float SegDist(const Vec3& p, const Vec3& a, const Vec3& b, float* tOut = nullptr) {
        const Vec3 ab = Sub(b, a);
        const float l2 = Dot(ab, ab);
        float t = l2 > 1e-6f ? Dot(Sub(p, a), ab) / l2 : 0.0f;
        t = std::clamp(t, 0.0f, 1.0f);
        if (tOut) *tOut = t;
        return Len(Sub(p, Add(a, Mul(ab, t))));
    }
    enum class Vis { Unknown, Surface, Occluded, Free, Outside };

    Vis Visibility(const DepthFrame& frame, const Cam& cam, const Vec3& axisPoint, float radius) {
        if (axisPoint.z <= 100.0f) return Vis::Unknown;
        const float n = Len(axisPoint);
        const Vec3 surface = Sub(axisPoint, Mul(axisPoint, radius / n));
        if (surface.z <= 100.0f) return Vis::Unknown;
        const int ix = static_cast<int>(std::lround(cam.cx + surface.x * cam.fx / surface.z));
        const int iy = static_cast<int>(std::lround(cam.cy + surface.y * cam.fy / surface.z));
        if (ix < 2 || iy < 2 || ix >= cam.w - 2 || iy >= cam.h - 2) return Vis::Outside;
        float nearest = 1e9f;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const float d = frame.data[static_cast<size_t>(iy + dy) * cam.w + (ix + dx)];
                if (d > 0.0f) nearest = std::min(nearest, d);
            }
        }
        if (nearest > 1e8f) return Vis::Unknown;
        const float difference = nearest - surface.z;
        if (difference < -45.0f) return Vis::Occluded;
        if (difference > 70.0f) return Vis::Free;
        return Vis::Surface;
    }
    struct TorsoSurface {
        bool valid = false;
        Vec3 a, b, axis, left, facing;
        float length = 0.0f;
        float radiusLeft0 = 0.0f, radiusLeft1 = 0.0f, radiusFront = 0.0f;
        float Residual(const Vec3& p, float* radialOut = nullptr, float* alongOut = nullptr) const {
            const Vec3 v = Sub(p, a);
            const float along = Dot(v, axis);
            const float t = std::clamp(along / std::max(length, 1.0f), 0.0f, 1.0f);
            const Vec3 w = Sub(v, Mul(axis, t * length));
            const float dl = Dot(w, left), df = Dot(w, facing);
            const float rl = Lerp(radiusLeft0, radiusLeft1, t);
            const float radial = std::sqrt((dl / rl) * (dl / rl) + (df / radiusFront) * (df / radiusFront));
            if (radialOut) *radialOut = radial;
            if (alongOut) *alongOut = along / std::max(length, 1.0f);
            float beyond = 0.0f;
            if (along < 0.0f) beyond = -along;
            else if (along > length) beyond = along - length;
            float distance;
            if (radial < 0.25f) {
                distance = (1.0f - radial) * std::min(rl, radiusFront);
            } else {
                const float gl = dl / (rl * rl * radial), gf = df / (radiusFront * radiusFront * radial);
                distance = std::fabs(radial - 1.0f) / std::max(1e-6f, std::sqrt(gl * gl + gf * gf));
            }
            return distance + beyond;
        }
    };
    struct TorsoFitResult {
        float pitch = 0.0f, roll = 0.0f, offsetLeft = 0.0f, offsetFacing = 0.0f;
        float score = 0.0f;
        Vec3 axis, left, facing, anchor;
    };

    inline void TorsoFrame(const Vec3& up, const Vec3& left, const Vec3& facing, float pitch, float roll, Vec3& axis, Vec3& leftB, Vec3& facingB) {
        const Vec3 tilted = Add(Mul(up, std::cos(pitch)), Mul(facing, std::sin(pitch)));
        axis = Norm(Add(Mul(tilted, std::cos(roll)), Mul(left, std::sin(roll))), up);
        leftB = Norm(Sub(left, Mul(axis, Dot(axis, left))), left);
        facingB = Norm(Sub(facing, Mul(axis, Dot(axis, facing))), facing);
    }

    float TorsoScore(const std::vector<const CloudPoint*>& points, const Vec3& headBody, const Vec3& up, const Vec3& left, const Vec3& facing,
                     float H, const SkeletonEstimator::Settings& cfg, float sigma, float pitch, float roll, float offsetLeft, float offsetFacing,
                     const TorsoFitResult* prior, TorsoFitResult* out) {
        Vec3 axis, leftB, facingB;
        TorsoFrame(up, left, facing, pitch, roll, axis, leftB, facingB);
        const Vec3 anchor = Add(headBody, Add(Mul(leftB, offsetLeft), Mul(facingB, offsetFacing)));
        const float headFraction = 0.935f;
        TorsoSurface surface;
        surface.valid = true;
        surface.axis = axis;
        surface.left = leftB;
        surface.facing = facingB;
        const Vec3 shoulder = Sub(anchor, Mul(axis, (headFraction - cfg.spineShoulderHeight) * H));
        const Vec3 baseJoint = Sub(anchor, Mul(axis, (headFraction - cfg.spineBaseHeight) * H));
        surface.b = shoulder;
        surface.a = Sub(baseJoint, Mul(axis, 0.05f * H));
        surface.length = Len(Sub(surface.b, surface.a));
        surface.radiusLeft0 = 0.105f * H;
        surface.radiusLeft1 = 0.125f * H;
        surface.radiusFront = 0.062f * H;
        float score = 0.0f;
        for (const CloudPoint* point : points) {
            const float r = surface.Residual(point->pos) / sigma;
            score += 1.0f / (1.0f + r * r * r * r * 0.35f + r * r);
        }
        {
            score -= 12.0f * ((pitch * pitch + roll * roll) / 0.5f);
            score -= 4.0f * ((offsetLeft * offsetLeft + offsetFacing * offsetFacing) / (35.0f * 35.0f));
            if (prior) {
                const float dp = (pitch - prior->pitch) / 0.25f, dr = (roll - prior->roll) / 0.25f;
                const float dl = (offsetLeft - prior->offsetLeft) / 60.0f, df = (offsetFacing - prior->offsetFacing) / 60.0f;
                score -= 24.0f * (dp * dp + dr * dr + dl * dl + df * df);
            }
        }
        if (out) { out->pitch = pitch; out->roll = roll; out->offsetLeft = offsetLeft; out->offsetFacing = offsetFacing; out->score = score;
                   out->axis = axis; out->left = leftB; out->facing = facingB; out->anchor = anchor; }
        return score;
    }

    TorsoFitResult FitTorso(const std::vector<const CloudPoint*>& points, const Vec3& headBody, const Vec3& up, const Vec3& left, const Vec3& facing,
                            float H, const SkeletonEstimator::Settings& cfg, float sigma, const TorsoFitResult* prior, bool acquire) {
        struct Start { float pitch, roll; };
        std::vector<Start> starts;
        if (prior) starts.push_back({ prior->pitch, prior->roll });
        starts.push_back({ 0.0f, 0.0f });
        if (acquire) {
            for (const float pitch : { 0.45f, -0.30f, 0.9f }) starts.push_back({ pitch, 0.0f });
            for (const float roll : { 0.35f, -0.35f }) starts.push_back({ 0.0f, roll });
        }
        TorsoFitResult best;
        float bestScore = -1e30f;
        for (const Start& start : starts) {
            float pitch = start.pitch, roll = start.roll;
            float offL = prior ? prior->offsetLeft : 0.0f, offF = prior ? prior->offsetFacing : 0.0f;
            float current = TorsoScore(points, headBody, up, left, facing, H, cfg, sigma, pitch, roll, offL, offF, prior, nullptr);
            for (const float angleStep : { 0.14f, 0.07f, 0.035f, 0.017f }) {
                const float offsetStep = angleStep * 220.0f;
                for (int pass = 0; pass < 2; ++pass) {
                    bool improved = false;
                    for (int dof = 0; dof < 4; ++dof) {
                        for (int sign = -1; sign <= 1; sign += 2) {
                            float p = pitch, r = roll, l = offL, f = offF;
                            if (dof == 0) p += sign * angleStep;
                            else if (dof == 1) r += sign * angleStep;
                            else if (dof == 2) l += sign * offsetStep;
                            else f += sign * offsetStep;
                            if (std::fabs(p) > 1.5f || std::fabs(r) > 1.0f || std::fabs(l) > 120.0f || std::fabs(f) > 160.0f) continue;
                            const float score = TorsoScore(points, headBody, up, left, facing, H, cfg, sigma, p, r, l, f, prior, nullptr);
                            if (score > current + 0.3f) { current = score; pitch = p; roll = r; offL = l; offF = f; improved = true; }
                        }
                    }
                    if (!improved) break;
                }
            }
            if (current > bestScore) {
                bestScore = current;
                TorsoScore(points, headBody, up, left, facing, H, cfg, sigma, pitch, roll, offL, offF, prior, &best);
            }
        }
        return best;
    }

    struct FitEnv {
        const DepthFrame* frame = nullptr;
        Cam cam;
        float sigma = 24.0f;
        const SkeletonEstimator::Settings* cfg = nullptr;
    };
    struct LimbSpec {
        Vec3 root;
        float L1 = 0, L2 = 0;
        float tipExtra = 0;
        float r1 = 0, r2 = 0;
        Vec3 d1Pred, d2Pred;
        Vec3 d1Rest, d2Rest;
        float restWeight = 0.0f;
        float freePenalty = 2.5f;
        float maxBendDegrees = 150.0f;
        bool knee = false;
        bool facingReliable = false;
        Vec3 facing, down, up;
        Vec3 outward;
        float legHingeWeight = 0.0f;
        float heightOffset = 0.0f;
        float minimumTipHeight = -1e9f;
        const TorsoSurface* torso = nullptr;
        bool avoidTorso = false;
        Vec3 legA[4], legB[4];
        int legSegments = 0;
        float legAvoidMm = 0.0f;
        float priorScale = 1.0f;
        int cls = -1000;
        float competitiveMargin = 0.0f;
    };

    inline float Angle(const Vec3& a, const Vec3& b) {
        return std::acos(std::clamp(Dot(a, b), -1.0f, 1.0f));
    }

    inline Vec3 Rotate(const Vec3& v, const Vec3& axis, float angle) {
        const float c = std::cos(angle), s = std::sin(angle);
        return Add(Add(Mul(v, c), Mul(Cross(axis, v), s)), Mul(axis, Dot(axis, v) * (1.0f - c)));
    }

    inline void Perpendiculars(const Vec3& d, Vec3& u1, Vec3& u2) {
        const Vec3 reference = std::fabs(d.y) < 0.9f ? Make(0, 1, 0) : Make(1, 0, 0);
        u1 = Norm(Cross(d, reference), Make(1, 0, 0));
        u2 = Norm(Cross(d, u1), Make(0, 0, 1));
    }
    struct LimbCostParts {
        float points = 0.0f;
        int pointsUsed = 0;
        float sampleCost[7] = {};
        int sampleVis[7] = {};
        float freeAndFar = 0.0f;
        float prior = 0.0f, priorWeight = 0.0f, angleToPredictedUpperDeg = 0.0f, angleToPredictedLowerDeg = 0.0f;
        float rest = 0.0f, bend = 0.0f, bendDeg = 0.0f, kneeForward = 0.0f, hinge = 0.0f, tipHeight = 0.0f, legAvoid = 0.0f, torsoAvoid = 0.0f;
        float total = 0.0f;
    };
#define PARTS(...) do { if (parts) { __VA_ARGS__; } } while (0)
    float LimbCost(const FitEnv& env, const LimbSpec& spec, const std::vector<const CloudPoint*>& points, size_t fullCount,
                   const Vec3& d1, const Vec3& d2, LimbCostParts* parts = nullptr) {
        const Vec3 elbow = Add(spec.root, Mul(d1, spec.L1));
        const Vec3 tip = Add(elbow, Mul(d2, spec.L2 + spec.tipExtra));
        const float sigma = env.sigma;
        float cost = 0.0f;
        {
            const Vec3 ab1 = Sub(elbow, spec.root), ab2 = Sub(tip, elbow);
            const float inv1 = 1.0f / std::max(1e-3f, Dot(ab1, ab1)), inv2 = 1.0f / std::max(1e-3f, Dot(ab2, ab2));
            const float invSigma = 1.0f / sigma;
            for (const CloudPoint* point : points) {
                const Vec3& p = point->pos;
                const Vec3 v1 = Sub(p, spec.root);
                const float t1 = std::clamp(Dot(v1, ab1) * inv1, 0.0f, 1.0f);
                const Vec3 d1v = Sub(v1, Mul(ab1, t1));
                const float r1 = std::fabs(std::sqrt(Dot(d1v, d1v)) - spec.r1);
                const Vec3 v2 = Sub(p, elbow);
                const float t2 = std::clamp(Dot(v2, ab2) * inv2, 0.0f, 1.0f);
                const Vec3 d2v = Sub(v2, Mul(ab2, t2));
                const float r2 = std::fabs(std::sqrt(Dot(d2v, d2v)) - spec.r2);
                const float x = std::min(r1, r2) * invSigma;
                float c = (x * x) / (1.0f + x * x * (1.0f / 6.0f));
                if (spec.competitiveMargin > 0.0f && !point->recovered && point->secondCls != kNone) {
                    const float alternative = point->secondCls == spec.cls ? point->bestCost : point->secondCost;
                    c = std::min(c, std::max(0.0f, alternative) + spec.competitiveMargin);
                }
                cost += c;
            }
        }
        if (!points.empty()) cost *= static_cast<float>(fullCount) / static_cast<float>(points.size());
        PARTS(parts->points = cost; parts->pointsUsed = static_cast<int>(points.size()));
        const bool havePoints = fullCount >= 6;
        struct Sample { Vec3 p; float radius; };
        Sample samples[7];
        int count = 0;
        samples[count++] = { Lerp(spec.root, elbow, 0.5f), spec.r1 };
        samples[count++] = { elbow, spec.r1 };
        for (int k = 1; k <= 4; ++k) samples[count++] = { Lerp(elbow, tip, k / 4.0f), spec.r2 };
        samples[count++] = { Lerp(elbow, tip, 0.12f), spec.r2 };
        for (int k = 0; k < count; ++k) {
            const float costBeforeSample = cost;
            const Vis vis = Visibility(*env.frame, env.cam, samples[k].p, samples[k].radius);
            if (vis == Vis::Free) cost += (k == 4 || k == 5) ? 2.5f : spec.freePenalty;
            if (havePoints && vis == Vis::Surface) {
                float nearest = 1e9f;
                for (const CloudPoint* point : points) nearest = std::min(nearest, Len(Sub(point->pos, samples[k].p)));
                if (nearest > samples[k].radius + 55.0f) cost += 0.8f;
            }
            PARTS(parts->sampleVis[k] = static_cast<int>(vis); parts->sampleCost[k] = cost - costBeforeSample; parts->freeAndFar += cost - costBeforeSample);
        }
        const float weight = 5.0f * spec.priorScale / (1.0f + static_cast<float>(fullCount) / 25.0f);
        const float a1 = Angle(d1, spec.d1Pred) / 0.35f, a2 = Angle(d2, spec.d2Pred) / 0.35f;
        cost += weight * (a1 * a1 + a2 * a2);
        PARTS(parts->prior = weight * (a1 * a1 + a2 * a2); parts->priorWeight = weight; parts->angleToPredictedUpperDeg = a1 * 0.35f * (180.0f / 3.14159265f); parts->angleToPredictedLowerDeg = a2 * 0.35f * (180.0f / 3.14159265f));
        if (spec.restWeight > 0.0f) {
            const float r1 = Angle(d1, spec.d1Rest) / 0.35f, r2 = Angle(d2, spec.d2Rest) / 0.35f;
            cost += spec.restWeight * (r1 * r1 + r2 * r2);
            PARTS(parts->rest = spec.restWeight * (r1 * r1 + r2 * r2));
        }
        const float bend = Angle(d1, d2) * kDeg;
        PARTS(parts->bendDeg = bend);
        if (bend > spec.maxBendDegrees) { const float x = (bend - spec.maxBendDegrees) / 10.0f; cost += x * x; PARTS(parts->bend = x * x); }
        if (spec.knee && spec.facingReliable) {
            const float forward = Dot(d2, spec.facing) - Dot(d1, spec.facing);
            if (forward > 0.06f && bend > 8.0f) { const float x = (forward - 0.06f) * 6.0f; cost += x * x; PARTS(parts->kneeForward = x * x); }
        }
        const float costBeforeHinge = cost;
        if (spec.knee && spec.legHingeWeight > 0.0f) {
            const float swing = Dot(d1, spec.outward);
            if (swing > 0.50f) { const float x = (swing - 0.50f) * 10.0f; cost += spec.legHingeWeight * x * x; }
            else if (swing < -0.30f) { const float x = (-0.30f - swing) * 10.0f; cost += spec.legHingeWeight * x * x; }
            const float sideways = std::fabs(Dot(d2, spec.outward) - swing);
            if (sideways > 0.30f) { const float x = (sideways - 0.30f) * 10.0f; cost += spec.legHingeWeight * x * x; }
        }
        PARTS(parts->hinge = cost - costBeforeHinge);
        if (spec.minimumTipHeight > -1e8f) {
            const float h = Dot(spec.up, tip) + spec.heightOffset;
            if (h < spec.minimumTipHeight - 40.0f) { const float x = (spec.minimumTipHeight - 40.0f - h) / 40.0f; cost += x * x; PARTS(parts->tipHeight = x * x); }
        }
        const float costBeforeLegAvoid = cost;
        if (spec.legSegments > 0 && spec.legAvoidMm > 0.0f) {
            for (const Vec3& q : { elbow, Lerp(elbow, tip, 0.5f), tip }) {
                for (int k = 0; k < spec.legSegments; ++k) {
                    const Vec3 ab = Sub(spec.legB[k], spec.legA[k]), aq = Sub(q, spec.legA[k]);
                    const float length2 = std::max(1e-3f, Dot(ab, ab));
                    const float t = std::clamp(Dot(aq, ab) / length2, 0.0f, 1.0f);
                    const float distance = Len(Sub(q, Add(spec.legA[k], Mul(ab, t))));
                    if (distance < spec.legAvoidMm) { const float x = (spec.legAvoidMm - distance) / 30.0f; cost += env.cfg->legAvoidWeight * x * x; }
                }
            }
        }
        PARTS(parts->legAvoid = cost - costBeforeLegAvoid);
        const float costBeforeTorsoAvoid = cost;
        if (spec.avoidTorso && spec.torso && spec.torso->valid) {
            for (const Vec3& q : { elbow, Lerp(elbow, tip, 0.5f), tip }) {
                float radial = 2.0f, along = 0.5f;
                spec.torso->Residual(q, &radial, &along);
                if (along > 0.0f && along < 1.05f && radial < 0.75f) { const float x = (0.75f - radial) * 4.0f; cost += x * x; }
            }
        }
        PARTS(parts->torsoAvoid = cost - costBeforeTorsoAvoid; parts->total = cost);
        return cost;
    }
    float SearchLimb(const FitEnv& env, const LimbSpec& spec, const std::vector<const CloudPoint*>& points, size_t fullCount,
                     Vec3& d1, Vec3& d2, float startStepDegrees) {
        float best = LimbCost(env, spec, points, fullCount, d1, d2);
        for (float step = startStepDegrees; step >= 1.4f; step *= 0.5f) {
            const float angle = step * kRad;
            for (int pass = 0; pass < 3; ++pass) {
                bool improved = false;
                for (int which = 0; which < 2; ++which) {
                    for (int axisIndex = 0; axisIndex < 2; ++axisIndex) {
                        for (int sign = -1; sign <= 1; sign += 2) {
                            Vec3& d = which == 0 ? d1 : d2;
                            Vec3 u1, u2;
                            Perpendiculars(d, u1, u2);
                            const Vec3 candidate = Norm(Rotate(d, axisIndex == 0 ? u1 : u2, sign * angle), d);
                            Vec3 c1 = which == 0 ? candidate : d1;
                            Vec3 c2 = which == 1 ? candidate : d2;
                            const float cost = LimbCost(env, spec, points, fullCount, c1, c2);
                            if (cost < best - 1e-3f) { best = cost; d = candidate; improved = true; }
                        }
                    }
                }
                if (!improved) break;
            }
        }
        return best;
    }
    bool MeanColour(const std::vector<CloudPoint>& cloud, const std::vector<int>& indices, float out[3]) {
        double sum[3] = { 0, 0, 0 };
        int count = 0;
        for (const int i : indices) {
            if (!cloud[static_cast<size_t>(i)].hasColour) continue;
            for (int c = 0; c < 3; ++c) sum[c] += cloud[static_cast<size_t>(i)].rgb[c];
            ++count;
        }
        if (count < 12) return false;
        for (int c = 0; c < 3; ++c) out[c] = static_cast<float>(sum[c] / count);
        return true;
    }
}
namespace {
    inline void ToYCbCr(uint8_t r, uint8_t g, uint8_t b, float& y, float& cb, float& cr) {
        y = 0.299f * r + 0.587f * g + 0.114f * b;
        cb = 128.0f + (-0.168736f * r - 0.331264f * g + 0.5f * b);
        cr = 128.0f + (0.5f * r - 0.418688f * g - 0.081312f * b);
    }

    inline bool SkinPixel(const SkeletonEstimator::SkinModel* model, uint8_t r, uint8_t g, uint8_t b) {
        float y, cb, cr;
        ToYCbCr(r, g, b, y, cb, cr);
        if (y < 30.0f) return false;
        if (model != nullptr && model->valid) return std::fabs(cb - model->cb) <= 12.0f && std::fabs(cr - model->cr) <= 12.0f;
        return cb >= 77.0f && cb <= 127.0f && cr >= 133.0f && cr <= 173.0f;
    }
    void MorphCross(const std::vector<uint8_t>& in, int W, int H, bool erode, std::vector<uint8_t>& out) {
        out.assign(in.size(), 0);
        auto at = [&](int x, int y) -> uint8_t { return (x >= 0 && x < W && y >= 0 && y < H) ? in[static_cast<size_t>(y) * W + x] : 0; };
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const uint8_t c = at(x, y), l = at(x - 1, y), r = at(x + 1, y), u = at(x, y - 1), d = at(x, y + 1);
                out[static_cast<size_t>(y) * W + x] = erode ? (c && l && r && u && d) : (c || l || r || u || d);
            }
        }
    }
    void MorphSquare(const std::vector<uint8_t>& in, int W, int H, int r, bool erode, std::vector<uint8_t>& out) {
        std::vector<uint8_t> tmp(in.size(), 0);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                uint8_t v = erode ? 1 : 0;
                for (int dx = -r; dx <= r; ++dx) {
                    const int xx = x + dx;
                    const uint8_t b = (xx >= 0 && xx < W) ? in[static_cast<size_t>(y) * W + xx] : 0;
                    if (erode) { if (!b) { v = 0; break; } } else if (b) { v = 1; break; }
                }
                tmp[static_cast<size_t>(y) * W + x] = v;
            }
        }
        out.assign(in.size(), 0);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                uint8_t v = erode ? 1 : 0;
                for (int dy = -r; dy <= r; ++dy) {
                    const int yy = y + dy;
                    const uint8_t b = (yy >= 0 && yy < H) ? tmp[static_cast<size_t>(yy) * W + x] : 0;
                    if (erode) { if (!b) { v = 0; break; } } else if (b) { v = 1; break; }
                }
                out[static_cast<size_t>(y) * W + x] = v;
            }
        }
    }
    void OpenOctagon(const std::vector<uint8_t>& in, int W, int H, int r, std::vector<uint8_t>& out) {
        const int s = std::max(0, static_cast<int>(std::lround(0.414 * r)));
        const int t = std::max(1, r - s);
        std::vector<uint8_t> a = in, b;
        if (s > 0) { MorphSquare(a, W, H, s, true, b); a.swap(b); }
        for (int k = 0; k < t; ++k) { MorphCross(a, W, H, true, b); a.swap(b); }
        for (int k = 0; k < t; ++k) { MorphCross(a, W, H, false, b); a.swap(b); }
        if (s > 0) { MorphSquare(a, W, H, s, false, b); a.swap(b); }
        out = a;
    }
}

SkeletonEstimator::SkinModel SkeletonEstimator::EstimateSkin(const DepthFrame& frame, const std::vector<uint8_t>* owner, uint8_t ownerCode,
                                                            const Vec3& head, float heightMm) {
    SkinModel model;
    const Cam cam = MakeCam(frame);
    if (cam.w <= 0 || cam.h <= 0 || !frame.color) return model;
    const size_t pixelCount = static_cast<size_t>(cam.w) * static_cast<size_t>(cam.h);
    if (frame.color->size() < pixelCount * 3 || frame.data.size() < pixelCount) return model;
    if (!(head.z > 300.0f) || !(heightMm > 500.0f)) return model;
    const bool useOwner = owner != nullptr && owner->size() >= pixelCount;
    const int cx = static_cast<int>(std::lround(cam.cx + head.x * cam.fx / head.z));
    const int cy = static_cast<int>(std::lround(cam.cy + head.y * cam.fy / head.z));
    const int half = std::clamp(static_cast<int>(std::lround(0.045f * heightMm * cam.fx / head.z)), 3, 40);
    std::vector<float> cbs, crs;
    for (int y = std::max(0, cy - half); y <= std::min(cam.h - 1, cy + half); ++y) {
        for (int x = std::max(0, cx - half); x <= std::min(cam.w - 1, cx + half); ++x) {
            const size_t i = static_cast<size_t>(y) * cam.w + x;
            const float d = frame.data[i];
            if (!(d > 0.0f) || d < head.z - 150.0f || d > head.z + 30.0f) continue;
            if (useOwner && (*owner)[i] != ownerCode) continue;
            const uint8_t* rgb = &(*frame.color)[i * 3];
            float yy, cb, cr;
            ToYCbCr(rgb[0], rgb[1], rgb[2], yy, cb, cr);
            if (yy < 40.0f || cb < 70.0f || cb > 135.0f || cr < 128.0f || cr > 180.0f) continue;
            cbs.push_back(cb);
            crs.push_back(cr);
        }
    }
    if (cbs.size() < 25) return model;
    std::nth_element(cbs.begin(), cbs.begin() + static_cast<long>(cbs.size() / 2), cbs.end());
    std::nth_element(crs.begin(), crs.begin() + static_cast<long>(crs.size() / 2), crs.end());
    model.cb = cbs[cbs.size() / 2];
    model.cr = crs[crs.size() / 2];
    model.valid = true;
    return model;
}

namespace {
    float HeadSkinShare(const DepthFrame& frame, const std::vector<uint8_t>* owner, uint8_t ownerCode, const Vec3& head, float heightMm, const SkeletonEstimator::SkinModel* model, int& pixels) {
        pixels = 0;
        if (!frame.color || !(head.z > 300.0f) || !(heightMm > 500.0f)) return -1.0f;
        const Cam cam = MakeCam(frame);
        const int w = cam.w, h = cam.h;
        const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (w <= 0 || h <= 0 || frame.color->size() < count * 3 || frame.data.size() < count) return -1.0f;
        const float fx = cam.fx;
        const int cx = static_cast<int>(std::lround(cam.cx + head.x * cam.fx / head.z));
        const int cy = static_cast<int>(std::lround(cam.cy + head.y * cam.fy / head.z));
        const int half = std::clamp(static_cast<int>(std::lround(0.045f * heightMm * fx / head.z)), 3, 40);
        const bool useOwner = owner != nullptr && owner->size() >= count;
        int total = 0, skin = 0;
        for (int y = std::max(0, cy - half); y <= std::min(h - 1, cy + half); ++y) {
            for (int x = std::max(0, cx - half); x <= std::min(w - 1, cx + half); ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                const float d = frame.data[i];
                if (!(d > 0.0f) || d < head.z - 150.0f || d > head.z + 30.0f) continue;
                if (useOwner && (*owner)[i] != ownerCode) continue;
                const uint8_t* rgb = &(*frame.color)[i * 3];
                ++total;
                if (SkinPixel(model, rgb[0], rgb[1], rgb[2])) ++skin;
            }
        }
        pixels = total;
        return total >= 20 ? static_cast<float>(skin) / static_cast<float>(total) : -1.0f;
    }
}

SkeletonEstimator::HandMeasurement SkeletonEstimator::MeasureHand(const DepthFrame& frame, const std::vector<uint8_t>* owner, uint8_t ownerCode,
                                                                 const Vec3& wrist, const Vec3& direction, float handLengthMm, float openLengthRatio,
                                                                 const SkinModel* skin) {
    HandMeasurement result;
    result.skinFraction = -1.0f;
    const Cam cam = MakeCam(frame);
    if (cam.w <= 0 || cam.h <= 0 || frame.data.size() < static_cast<size_t>(cam.w) * static_cast<size_t>(cam.h)) return result;
    const float directionLength = Len(direction);
    TRACE_LOCAL(result.handLengthMm = handLengthMm);
    if (!(directionLength > 0.5f) || !(handLengthMm > 60.0f)) { TRACE_LOCAL(result.reject = "no forearm direction or hand length"); return result; }
    const float Lh = handLengthMm;
    const Vec3 dir = Mul(direction, 1.0f / directionLength);
    const Vec3 centre = Add(wrist, Mul(dir, Lh * 0.5f));
    TRACE_LOCAL(result.centreDepth = centre.z);
    if (!(centre.z > 400.0f) || !(centre.z < 6000.0f)) { TRACE_LOCAL(result.reject = "hand centre depth outside 0.4 to 6 m"); return result; }

    result.pixelsAcross = Lh * cam.fx / centre.z;
    if (result.pixelsAcross < 9.0f) { TRACE_LOCAL(result.reject = "hand narrower than 9 pixels (too far away)"); return result; }

    const size_t pixelTotal = static_cast<size_t>(cam.w) * static_cast<size_t>(cam.h);
    const bool useOwner = owner != nullptr && owner->size() >= pixelTotal;
    const bool haveColour = frame.color && frame.color->size() >= pixelTotal * 3;
    const float sphere = Lh * 0.9f;
    const int halfX = std::clamp(static_cast<int>(std::ceil(Lh * cam.fx / centre.z)) + 2, 4, 90);
    const int halfY = std::clamp(static_cast<int>(std::ceil(Lh * cam.fy / centre.z)) + 2, 4, 90);
    const int centreX = static_cast<int>(std::lround(cam.cx + centre.x * cam.fx / centre.z));
    const int centreY = static_cast<int>(std::lround(cam.cy + centre.y * cam.fy / centre.z));
    const int x0 = std::max(0, centreX - halfX), x1 = std::min(cam.w - 1, centreX + halfX);
    const int y0 = std::max(0, centreY - halfY), y1 = std::min(cam.h - 1, centreY + halfY);
    TRACE_LOCAL(result.centreX = centreX; result.centreY = centreY; result.roiWidth = x1 - x0 + 1; result.roiHeight = y1 - y0 + 1);
    if (x1 < x0 || y1 < y0) { TRACE_LOCAL(result.reject = "region of interest outside the image"); return result; }
    {
        const int margin = static_cast<int>(std::ceil(0.6f * Lh * cam.fx / centre.z));
        if (centreX - margin < 0 || centreX + margin >= cam.w || centreY - margin < 0 || centreY + margin >= cam.h) { TRACE_LOCAL(result.reject = "hand too close to the image border"); return result; }
    }
    const int W = x1 - x0 + 1, Hh = y1 - y0 + 1;
    const size_t roiCount = static_cast<size_t>(W) * static_cast<size_t>(Hh);
    std::vector<float> rawZ(roiCount, 0.0f);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const size_t frameIndex = static_cast<size_t>(y) * static_cast<size_t>(cam.w) + static_cast<size_t>(x);
            const float d = frame.data[frameIndex];
            if (!(d > 0.0f)) continue;
            if (useOwner) {
                const uint8_t o = (*owner)[frameIndex];
                if (o != 0 && o != ownerCode) continue;
            }
            rawZ[static_cast<size_t>(y - y0) * static_cast<size_t>(W) + static_cast<size_t>(x - x0)] = d;
        }
    }
    const bool smoothDepth = result.pixelsAcross >= 28.0f;
    std::vector<Vec3> pos(roiCount);
    std::vector<float> along(roiCount, 0.0f);
    std::vector<uint8_t> valid(roiCount, 0);
    for (int y = 0; y < Hh; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            if (!(rawZ[i] > 0.0f)) continue;
            float neighbours[9];
            int count = 0;
            for (int oy = -1; oy <= 1; ++oy) for (int ox = -1; ox <= 1; ++ox) {
                const int nx = x + ox, ny = y + oy;
                if (nx < 0 || ny < 0 || nx >= W || ny >= Hh) continue;
                const float v = rawZ[static_cast<size_t>(ny) * static_cast<size_t>(W) + static_cast<size_t>(nx)];
                if (v > 0.0f) neighbours[count++] = v;
            }
            float d = rawZ[i];
            if (smoothDepth && count >= 5) { std::nth_element(neighbours, neighbours + count / 2, neighbours + count); d = neighbours[count / 2]; }
            pos[i] = Make((x + x0 - cam.cx) * d / cam.fx, (y + y0 - cam.cy) * d / cam.fy, d);
            along[i] = Dot(Sub(pos[i], wrist), dir);
            valid[i] = 1;
        }
    }
    auto inside = [&](size_t i) {
        if (Len(Sub(pos[i], centre)) > sphere) return false;
        const float a = along[i];
        if (a < -0.12f * Lh || a > 1.25f * Lh) return false;
        const Vec3 radial = Sub(Sub(pos[i], wrist), Mul(dir, a));
        return Len(radial) <= 0.55f * Lh;
    };
    std::vector<size_t> candidates;
    std::vector<float> candidateDepth;
    for (size_t i = 0; i < roiCount; ++i) {
        if (!valid[i]) continue;
        if (Len(Sub(pos[i], centre)) <= 0.35f * Lh) { candidates.push_back(i); candidateDepth.push_back(pos[i].z); }
    }
    TRACE_LOCAL(result.candidates = static_cast<int>(candidates.size()));
    if (candidates.size() < 6) { TRACE_LOCAL(result.reject = "fewer than 6 depth pixels near the hand centre"); return result; }
    std::vector<float> sortedDepth = candidateDepth;
    std::nth_element(sortedDepth.begin(), sortedDepth.begin() + static_cast<long>(sortedDepth.size() / 2), sortedDepth.end());
    const float seedDepth = sortedDepth[sortedDepth.size() / 2];
    TRACE_LOCAL(result.seedDepth = seedDepth);
    std::vector<uint8_t> inRegion(roiCount, 0), escaped(roiCount, 0);
    std::vector<size_t> stack;
    for (size_t k = 0; k < candidates.size(); ++k) {
        if (std::fabs(candidateDepth[k] - seedDepth) <= 45.0f && inside(candidates[k])) { inRegion[candidates[k]] = 1; stack.push_back(candidates[k]); }
    }
    const float noiseScale = frame.isKinectV2 ? 1.0f : 1.5f;
    int escapeCount = 0;
    size_t regionCount = stack.size();
    while (!stack.empty()) {
        const size_t i = stack.back();
        stack.pop_back();
        const int x = static_cast<int>(i % static_cast<size_t>(W)), y = static_cast<int>(i / static_cast<size_t>(W));
        const float sigma = noiseScale * (pos[i].z / 1000.0f) * (pos[i].z / 1000.0f);
        const float tolerance = smoothDepth ? 10.0f + 2.2f * sigma
                                            : 12.0f + 3.0f * sigma;
        static const int dx[4] = { 1, -1, 0, 0 }, dy[4] = { 0, 0, 1, -1 };
        for (int n = 0; n < 4; ++n) {
            const int nx = x + dx[n], ny = y + dy[n];
            if (nx < 0 || ny < 0 || nx >= W || ny >= Hh) continue;
            const size_t j = static_cast<size_t>(ny) * static_cast<size_t>(W) + static_cast<size_t>(nx);
            if (!valid[j] || inRegion[j] || escaped[j]) continue;
            if (std::fabs(pos[j].z - pos[i].z) > tolerance) continue;
            if (inside(j)) { inRegion[j] = 1; ++regionCount; stack.push_back(j); }
            else if (along[j] >= -0.12f * Lh) { escaped[j] = 1; ++escapeCount; }
        }
    }
    result.pixels = static_cast<int>(regionCount);

    const float openArea = 0.324f * Lh * Lh;
    const float pixelArea = centre.z * centre.z / (cam.fx * cam.fy);
    const float expectedPixels = openArea / pixelArea;
    TRACE_LOCAL(result.expectedPixels = expectedPixels; result.escapePixels = escapeCount);
    if (regionCount < 12 || static_cast<float>(regionCount) < 0.22f * expectedPixels) { TRACE_LOCAL(result.reject = "connected hand region smaller than 12 pixels or 22 % of an open hand"); return result; }
    if (static_cast<float>(regionCount) > 2.0f * expectedPixels) { TRACE_LOCAL(result.reject = "connected region more than twice the area of an open hand"); return result; }
    if (escapeCount >= std::max(5, static_cast<int>(0.10f * static_cast<float>(regionCount)))) { result.merged = true; TRACE_LOCAL(result.reject = "merged: the region continues into a neighbouring surface (escape pixels >= 10 %)"); return result; }

    struct Pixel { size_t i; int x, y; float along; bool skin; };
    std::vector<Pixel> kept;
    kept.reserve(regionCount);
    for (size_t i = 0; i < roiCount; ++i) {
        if (inRegion[i]) kept.push_back({ i, static_cast<int>(i % static_cast<size_t>(W)), static_cast<int>(i / static_cast<size_t>(W)), along[i], false });
    }
    bool useColour = false;
    float anchor = 0.0f;
    if (haveColour) {
        double luminance = 0.0;
        size_t handZone = 0, skinZone = 0;
        for (Pixel& p : kept) {
            const uint8_t* rgb = &(*frame.color)[(static_cast<size_t>(p.y + y0) * cam.w + static_cast<size_t>(p.x + x0)) * 3];
            luminance += 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
            p.skin = SkinPixel(skin, rgb[0], rgb[1], rgb[2]);
            if (p.along >= 0.05f * Lh) { ++handZone; if (p.skin) ++skinZone; }
        }
        luminance /= static_cast<double>(kept.size());
        if (handZone > 0 && luminance > 25.0 && luminance < 245.0) {
            result.skinFraction = static_cast<float>(skinZone) / static_cast<float>(handZone);
            if (result.skinFraction >= 0.35f && skinZone >= 10) {
                useColour = true;
                std::vector<uint8_t> skinMap(roiCount, 0);
                for (const Pixel& p : kept) skinMap[p.i] = p.skin ? 1 : 0;
                for (Pixel& p : kept) {
                    if (p.skin) continue;
                    int around = 0;
                    for (int oy = -1; oy <= 1; ++oy) for (int ox = -1; ox <= 1; ++ox) {
                        if (!ox && !oy) continue;
                        const int nx = p.x + ox, ny = p.y + oy;
                        if (nx >= 0 && ny >= 0 && nx < W && ny < Hh) around += skinMap[static_cast<size_t>(ny) * W + nx];
                    }
                    if (around >= 6) p.skin = true;
                }
                size_t forearm = 0, forearmSkin = 0;
                std::vector<float> skinAlong;
                for (const Pixel& p : kept) {
                    if (p.along <= 0.12f * Lh) { ++forearm; if (p.skin) ++forearmSkin; }
                    if (p.skin) skinAlong.push_back(p.along);
                }
                if (forearm >= 8 && forearmSkin * 2 < forearm && skinAlong.size() >= 10) {
                    std::sort(skinAlong.begin(), skinAlong.end());
                    anchor = std::clamp(skinAlong[skinAlong.size() / 10], 0.0f, 0.3f * Lh);
                }
            }
        }
    }
    result.usedColour = useColour;
    TRACE_LOCAL(result.anchor = anchor);
    const float handStart = anchor > 0.0f ? anchor + 0.05f * Lh : 0.12f * Lh;
    std::vector<const Pixel*> hand;
    hand.reserve(kept.size());
    double areaMm2 = 0.0;
    for (const Pixel& p : kept) {
        if (useColour && !p.skin) continue;
        if (p.along < anchor) continue;
        if (p.along >= handStart) {
            hand.push_back(&p);
            areaMm2 += static_cast<double>(pos[p.i].z) * pos[p.i].z / (static_cast<double>(cam.fx) * cam.fy);
        }
    }
    TRACE_LOCAL(result.handStart = handStart; result.handPixels = static_cast<int>(hand.size()));
    if (hand.size() < 10) { TRACE_LOCAL(result.reject = "fewer than 10 pixels beyond the wrist"); return result; }

    std::vector<float> reach;
    reach.reserve(hand.size());
    for (const Pixel* p : hand) reach.push_back(p->along);
    std::sort(reach.begin(), reach.end());
    const float far = reach[std::min(reach.size() - 1, static_cast<size_t>(static_cast<float>(reach.size()) * 0.97f))];
    result.lengthRatio = (far - anchor) / Lh;
    TRACE_LOCAL(result.far = far);
    result.areaRatio = static_cast<float>(areaMm2) / (0.86f * openArea);
    if (result.areaRatio > 1.7f) {
        result.merged = true;
        TRACE_LOCAL(result.reject = "merged: area more than 1.7 times an open hand"); return result;
    }
    float solidity = 0.0f;
    bool solidityKnown = false;
    {
        std::vector<std::pair<int, int>> pts;
        pts.reserve(hand.size());
        for (const Pixel* p : hand) pts.emplace_back(p->x, p->y);
        std::sort(pts.begin(), pts.end());
        pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
        if (pts.size() >= 12) {
            auto cross = [](const std::pair<int, int>& o, const std::pair<int, int>& a, const std::pair<int, int>& b) {
                return static_cast<long long>(a.first - o.first) * (b.second - o.second) - static_cast<long long>(a.second - o.second) * (b.first - o.first);
            };
            std::vector<std::pair<int, int>> hull(2 * pts.size());
            size_t k = 0;
            for (size_t i = 0; i < pts.size(); ++i) {
                while (k >= 2 && cross(hull[k - 2], hull[k - 1], pts[i]) <= 0) --k;
                hull[k++] = pts[i];
            }
            for (size_t i = pts.size() - 1, t = k + 1; i > 0; --i) {
                while (k >= t && cross(hull[k - 2], hull[k - 1], pts[i - 1]) <= 0) --k;
                hull[k++] = pts[i - 1];
            }
            if (k > 1) --k;
            hull.resize(k);
            if (hull.size() >= 3) {
                double twiceArea = 0.0, perimeter = 0.0;
                for (size_t i = 0; i < hull.size(); ++i) {
                    const auto& a = hull[i];
                    const auto& b = hull[(i + 1) % hull.size()];
                    twiceArea += static_cast<double>(a.first) * b.second - static_cast<double>(b.first) * a.second;
                    perimeter += std::hypot(static_cast<double>(b.first - a.first), static_cast<double>(b.second - a.second));
                }
                const double hullPixels = std::fabs(twiceArea) * 0.5 + perimeter * 0.5 + 1.0;
                solidity = static_cast<float>(std::min(1.0, static_cast<double>(pts.size()) / hullPixels));
                solidityKnown = true;
            }
        }
    }
    result.solidity = solidityKnown ? solidity : 0.0f;
    const float across = result.pixelsAcross;
    bool fingersKnown = false;
    if (across >= 26.0f) {
        const int r = std::clamp(static_cast<int>(std::lround(0.136f * across)), 1, 14);
        std::vector<uint8_t> bitmap(roiCount, 0), opened;
        for (const Pixel* p : hand) bitmap[p->i] = 1;
        OpenOctagon(bitmap, W, Hh, r, opened);
        std::vector<uint8_t> residue(roiCount, 0);
        for (const Pixel* p : hand) residue[p->i] = (bitmap[p->i] && !opened[p->i]) ? 1 : 0;
        const size_t minPiece = std::max<size_t>(3, static_cast<size_t>(0.004f * static_cast<float>(hand.size())));
        size_t residuePixels = 0;
        int pieces = 0;
        std::vector<uint8_t> seen(roiCount, 0);
        std::vector<size_t> flood;
        for (const Pixel* p : hand) {
            if (!residue[p->i] || seen[p->i]) continue;
            size_t size = 0;
            flood.assign(1, p->i);
            seen[p->i] = 1;
            while (!flood.empty()) {
                const size_t i = flood.back();
                flood.pop_back();
                ++size;
                const int x = static_cast<int>(i % static_cast<size_t>(W)), y = static_cast<int>(i / static_cast<size_t>(W));
                for (int oy = -1; oy <= 1; ++oy) for (int ox = -1; ox <= 1; ++ox) {
                    const int nx = x + ox, ny = y + oy;
                    if (nx < 0 || ny < 0 || nx >= W || ny >= Hh) continue;
                    const size_t j = static_cast<size_t>(ny) * static_cast<size_t>(W) + static_cast<size_t>(nx);
                    if (residue[j] && !seen[j]) { seen[j] = 1; flood.push_back(j); }
                }
            }
            if (size >= minPiece) { residuePixels += size; ++pieces; }
        }
        result.fingerFraction = static_cast<float>(residuePixels) / static_cast<float>(hand.size());
        result.fingerPieces = pieces;
        fingersKnown = true;
    }
    const float colourBoost = useColour ? 1.2f : 1.0f;
    const float wLength = 1.2f * std::clamp((across - 8.0f) / 12.0f, 0.0f, 1.0f);
    const float wSolidity = solidityKnown ? 0.6f * colourBoost * std::clamp((across - 18.0f) / 14.0f, 0.0f, 1.0f) : 0.0f;
    const float wFingers = fingersKnown ? 0.8f * colourBoost * std::clamp((across - 26.0f) / 14.0f, 0.0f, 1.0f) : 0.0f;
    const float wArea = 0.4f * std::clamp((across - 8.0f) / 12.0f, 0.0f, 1.0f);
    const float sLength = std::clamp((result.lengthRatio - openLengthRatio) / 0.18f, -1.0f, 1.0f);
    const float sSolidity = std::clamp((0.86f - solidity) / 0.08f, -0.15f, 1.0f);
    const float sFingers = result.fingerFraction > 0.85f ? 0.0f : std::clamp((result.fingerFraction - 0.10f) / 0.10f, -0.15f, 1.0f);
    const float sArea = std::clamp((result.areaRatio - 0.78f) / 0.20f, -1.0f, 1.0f);
    const float weightSum = wLength + wSolidity + wFingers + wArea;
    TRACE_LOCAL(result.sLength = sLength; result.sSolidity = sSolidity; result.sFingers = sFingers; result.sArea = sArea; result.wLength = wLength; result.wSolidity = wSolidity; result.wFingers = wFingers; result.wArea = wArea);
    if (weightSum < 0.4f) { TRACE_LOCAL(result.reject = "hand too small in the image for any feature to count"); return result; }
    const float resolutionTrust = std::clamp((across - 12.0f) / 14.0f, 0.35f, 1.0f);
    result.score = resolutionTrust * std::clamp((wLength * sLength + wSolidity * sSolidity + wFingers * sFingers + wArea * sArea) / weightSum, -1.0f, 1.0f);
    result.quality = std::clamp(weightSum / 2.2f, 0.0f, 1.0f) * (useColour ? 1.0f : 0.9f);
    TRACE_LOCAL(result.resolutionTrust = resolutionTrust; result.reject = "measured");
    result.valid = true;
    return result;
}

namespace {
    void StepHand(const SkeletonEstimator::Settings& cfg, SkeletonEstimator::HandData& hand, float& quality, int& missed,
                  const SkeletonEstimator::HandMeasurement& m, TraceJson* tj = nullptr, const char* traceName = "") {
        using HS = Humanoid::HandState;
#ifdef ONLYKINECT_TRACE
        const HS stateBefore = hand.state; const float scoreBefore = hand.score, qualityBefore = quality; const int missedBefore = missed;
        float traceGain = 0.0f;
        auto emit = [&](const char* reason) {
            if (!tj) return;
            static const char* names[] = { "Unknown", "Open", "Closed", "Lasso" };
            tj->BeginObject(traceName);
            tj->BeginObject("measurement");
            tj->Str("result", m.reject); tj->Bool("valid", m.valid); tj->Bool("merged", m.merged); tj->Bool("usedColour", m.usedColour);
            tj->Num("handLengthMm", m.handLengthMm, 1); tj->Num("centreDepthMm", m.centreDepth, 0); tj->Num("pixelsAcross", m.pixelsAcross, 1); tj->Int("centreX", m.centreX); tj->Int("centreY", m.centreY); tj->Int("roiW", m.roiWidth); tj->Int("roiH", m.roiHeight);
            tj->Int("candidatePixelsNearCentre", m.candidates); tj->Num("seedDepthMm", m.seedDepth, 0); tj->Int("regionPixels", m.pixels); tj->Num("expectedOpenHandPixels", m.expectedPixels, 1); tj->Int("escapePixels", m.escapePixels);
            tj->Num("skinFraction", m.skinFraction, 3); tj->Num("anchorMm", m.anchor, 1); tj->Num("handStartMm", m.handStart, 1); tj->Int("handPixels", m.handPixels); tj->Num("farReachMm", m.far, 1);
            tj->Num("lengthRatio", m.lengthRatio, 3); tj->Num("solidity", m.solidity, 3); tj->Num("areaRatio", m.areaRatio, 3); tj->Num("fingerFraction", m.fingerFraction, 3); tj->Int("fingerPieces", m.fingerPieces);
            tj->Floats("featureScores[length,solidity,fingers,area]", &m.sLength, 4, 3);
            tj->Floats("featureWeights[length,solidity,fingers,area]", &m.wLength, 4, 3);
            tj->Num("resolutionTrust", m.resolutionTrust, 3); tj->Num("score", m.score, 3); tj->Num("quality", m.quality, 3);
            tj->EndObject();
            tj->BeginObject("stateMachine[score is smoothed; Open <-> Closed needs |score| > enterScore, back to Unknown below leaveScore]");
            tj->Str("stateBefore", names[std::min(3, static_cast<int>(stateBefore))]); tj->Num("scoreBefore", scoreBefore, 3); tj->Num("smoothingGain", traceGain, 3); tj->Num("scoreAfter", hand.score, 3);
            tj->Num("qualityBefore", qualityBefore, 3); tj->Num("qualityAfter", quality, 3); tj->Int("missedBefore", missedBefore); tj->Int("missedAfter", missed); tj->Int("framesToForget", cfg.handFramesToForget);
            tj->Num("enterScore", cfg.handEnterScore, 3); tj->Num("leaveScore", cfg.handLeaveScore, 3);
            tj->Str("stateAfter", names[std::min(3, static_cast<int>(hand.state))]); tj->Num("confidence", hand.confidence, 3); tj->Str("reason", reason);
            tj->EndObject();
            tj->EndObject();
        };
#endif
        hand.last = m;
        if (m.valid) {
            missed = 0;
            const float gain = cfg.handScoreSmoothing * (0.4f + 0.6f * m.quality);
            TRACE_LOCAL(traceGain = gain);
            hand.score += gain * (m.score - hand.score);
            quality += 0.3f * (m.quality - quality);
        } else {
            missed = std::min(missed + 1, 1000);
            hand.score *= 0.92f;
            quality *= 0.85f;
        }
        if (missed > cfg.handFramesToForget) {
            hand.state = HS::Unknown;
            hand.confidence = 0.0f;
            hand.score = 0.0f;
            quality = 0.0f;
            TRACE_LOCAL(emit("no valid measurement for too many frames: forgotten, Unknown"));
            return;
        }
        const float enter = cfg.handEnterScore, leave = cfg.handLeaveScore;
        HS next = HS::Unknown;
        if (hand.state == HS::Open) {
            next = hand.score < -enter ? HS::Closed : (hand.score < leave ? HS::Unknown : HS::Open);
        } else if (hand.state == HS::Closed) {
            next = hand.score > enter ? HS::Open : (hand.score > -leave ? HS::Unknown : HS::Closed);
        } else {
            next = hand.score > enter ? HS::Open : (hand.score < -enter ? HS::Closed : HS::Unknown);
        }
        hand.state = next;
        hand.confidence = next == HS::Unknown ? 0.0f : std::clamp(std::fabs(hand.score) / 0.7f, 0.0f, 1.0f) * std::clamp(quality / 0.6f, 0.0f, 1.0f);
#ifdef ONLYKINECT_TRACE
        {
            const char* reason = !m.valid ? "no valid measurement this frame: score decays x0.92 and holds the state until forgotten"
                : next == stateBefore ? "score has not crossed a threshold: state kept"
                : next == HS::Unknown ? "score fell inside the leave band: Unknown"
                : next == HS::Open ? "score above the enter threshold: Open" : "score below minus the enter threshold: Closed";
            emit(reason);
        }
#endif
    }
}

void SkeletonEstimator::Update(const std::shared_ptr<const HumanoidDetector::BodySegmentation>& segmentation,
                               const DepthFrame& frame, double timeSeconds) {
    const auto frameStart = std::chrono::steady_clock::now();
    struct Timer {
        float& average;
        float* ring;
        int& count;
        int& pos;
        float clampMs;
        std::chrono::steady_clock::time_point start;
        ~Timer() {
            const float ms = std::min(std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count(), clampMs);
            ring[pos] = ms;
            pos = (pos + 1) % 15;
            count = std::min(15, count + 1);
            float sorted[15];
            for (int i = 0; i < count; ++i) sorted[i] = ring[i];
            std::sort(sorted, sorted + count);
            average = sorted[count / 2];
        }
    } timer{ averageFrameMs, recentFrameMs, recentFrameCount, recentFramePos, settings.timeBudgetMs > 0.0f ? settings.timeBudgetMs * settings.stallClampFactor : 1.0e9f, frameStart };
    skeletons.clear();
    const Settings& cfg = settings;
    std::set<int> seen;
#ifdef ONLYKINECT_TRACE
    TraceJson traceDoc;
    traceJson = traceEnabled ? &traceDoc : nullptr;
    struct TraceFinish {
        SkeletonEstimator& owner; TraceJson& doc;
        ~TraceFinish() { if (owner.traceJson) { doc.EndObject(); owner.traceText = doc.Take(); owner.traceJson = nullptr; } }
    } traceFinish{ *this, traceDoc };
    if (traceJson) {
        traceJson->BeginObject();
        traceJson->Num("seconds", timeSeconds, 3);
        if (!traceSettingsWritten) { DumpSettings(traceDoc, settings); traceSettingsWritten = true; }
    }
#endif
    if (cfg.adaptiveQuality && cfg.timeBudgetMs > 0.0f) {
        overloadFrames = averageFrameMs > cfg.timeBudgetMs * 1.05f ? overloadFrames + 1 : 0;
        underloadFrames = averageFrameMs < cfg.timeBudgetMs * 0.75f ? underloadFrames + 1 : 0;
        if (overloadFrames >= cfg.framesToLowerQuality && qualityLevel < 2) { ++qualityLevel; overloadFrames = 0; }
        else if (underloadFrames >= cfg.framesToRaiseQuality && qualityLevel > 0) { --qualityLevel; underloadFrames = 0; }
    } else {
        qualityLevel = 0;
    }
    if (cfg.forceQualityLevel >= 0) qualityLevel = std::min(2, cfg.forceQualityLevel);
    const int level = qualityLevel;
    const int fitPointLimit = level == 0 ? cfg.maximumFitPoints : (level == 1 ? cfg.maximumFitPoints / 2 : cfg.maximumFitPoints / 3);
    const int torsoPointLimit = level == 0 ? cfg.maximumTorsoFitPoints : (level == 1 ? 80 : 50);
    const bool fastAllowed = true;
    TRACE(traceJson->Int("qualityLevel", level); traceJson->Num("averageFrameMs", averageFrameMs, 2); traceJson->Int("overloadFrames", overloadFrames); traceJson->Int("underloadFrames", underloadFrames);
          traceJson->Int("fitPointLimit", fitPointLimit); traceJson->Int("torsoPointLimit", torsoPointLimit); traceJson->Int("segmentedPeople", segmentation ? static_cast<int>(segmentation->people.size()) : -1));

#ifdef ONLYKINECT_TRACE
    TraceScope tracePersons(traceJson, "persons", true);
#endif
    if (segmentation) {
        std::vector<const Segmented*> order;
        for (const Segmented& sp : segmentation->people) order.push_back(&sp);
        if (static_cast<int>(order.size()) > cfg.maximumSkeletons) {
            std::stable_sort(order.begin(), order.end(), [](const Segmented* a, const Segmented* b) {
                return a->parts[static_cast<size_t>(Part::Torso)].pointCount > b->parts[static_cast<size_t>(Part::Torso)].pointCount;
            });
        }
        int done = 0;
        for (const Segmented* spPointer : order) {
            const Segmented& sp = *spPointer;
            if (done >= cfg.maximumSkeletons) { seen.insert(sp.id); continue; }
            ++done;
            std::shared_ptr<PersonState>& slot = states[sp.id];
            if (!slot) {
                slot = std::make_shared<PersonState>();
                slot->id = sp.id;
                slot->firstTime = timeSeconds;
                slot->lastTime = timeSeconds - 1.0 / 30.0;
            }
            PersonState& st = *slot;
            seen.insert(sp.id);
#ifdef ONLYKINECT_TRACE
            TraceScope tracePerson(traceJson, nullptr);
            TRACE(traceJson->Int("id", sp.id); traceJson->Int("frames", st.frames); traceJson->Num("segmentedHeightMm", sp.heightMm, 0); traceJson->Bool("headUsed", sp.headUsed); traceJson->Num("airborneMm", sp.airborneMm, 0);
                  traceJson->Num("heightOffsetMm", sp.heightOffset, 0); traceJson->Vec("up", sp.up, 3); traceJson->Vec("right", sp.right, 3); traceJson->Vec("forward", sp.forward, 3));
#endif

            const float dt = std::clamp(static_cast<float>(timeSeconds - st.lastTime), 0.005f, 0.100f);
            ++st.frames;
            st.lastSegmentedTime = timeSeconds;
            st.heightMm = st.heightMm > 0.0f ? Lerp(st.heightMm, sp.heightMm, 0.1f) : sp.heightMm;
            float standingReading = sp.heightMm;
            {
                const PersonState::Filter& hips = st.filters[Index(JT::SpineBase)];
                const PersonState::Filter& neckJoint = st.filters[Index(JT::Neck)];
                if (sp.headUsed && st.frames > 15 && hips.initialised && neckJoint.initialised) {
                    const Vec3 spine = Sub(neckJoint.position, hips.position);
                    const float spineLength = Len(spine);
                    if (spineLength > 100.0f) {
                        st.leanCosEma += 0.02f * (std::clamp(Dot(spine, sp.up) / spineLength, 0.0f, 1.0f) - st.leanCosEma);
                        const float cosLean = st.leanCosEma;
                        if (cosLean > 0.60f && cosLean < 0.97f) standingReading = sp.heightMm * (1.0f + cfg.leanHeightFactor * (1.0f - cosLean));
                    }
                }
            }
            if (st.standingMm <= 0.0f) {
                st.standingMm = sp.heightMm;
                st.standingFromHead = sp.headUsed;
            } else if (sp.headUsed && !st.standingFromHead) {
                st.standingMm = standingReading;
                st.standingFromHead = true;
            } else if (sp.headUsed) {
                st.standingRisingFrames = standingReading > st.standingMm * 1.03f ? st.standingRisingFrames + 1 : 0;
                const float riseRate = (st.frames < 90 && st.standingRisingFrames >= 5) ? 0.20f : 0.03f;
                if (standingReading > st.standingMm) st.standingMm = Lerp(st.standingMm, sp.airborneMm > 0.0f ? st.standingMm : standingReading, riseRate);
                else st.standingMm = Lerp(st.standingMm, standingReading, 1.0f - std::exp(-dt * cfg.standingHeightDecayPerSecond));
                const float lower = (st.standingMm - standingReading) / st.standingMm;
                if (sp.airborneMm <= 0.0f && lower > 0.03f && lower < 0.08f) {
                    if (++st.standingLowFrames > 45) st.standingMm = Lerp(st.standingMm, standingReading, 0.05f);
                } else {
                    st.standingLowFrames = 0;
                }
            }
            const float H = st.standingMm;
            const float groundOffset = sp.heightOffset - sp.airborneMm;
            TRACE(traceJson->BeginObject("height"); traceJson->Num("standingMm", H, 1); traceJson->Num("reading", standingReading, 1); traceJson->Num("leanCosEma", st.leanCosEma, 3); traceJson->Int("risingFrames", st.standingRisingFrames); traceJson->EndObject());
            const float yawBefore = st.yaw;
            UpdateYaw(cfg, st, sp, timeSeconds, dt, traceJson);
            const bool bodyTurning = st.turning || std::fabs(st.yaw - yawBefore) > 5.0f;
            const float cosYaw = std::cos(st.yaw * kRad);
            const float sinYaw = std::sin(st.yaw * kRad);
            const bool facingSure = std::fabs(cosYaw) > 0.5f;

            Basis basis;
            basis.up = sp.up;
            basis.down = Mul(sp.up, -1.0f);
            basis.left = Norm(Add(Mul(sp.right, cosYaw), Mul(sp.forward, sinYaw)), sp.right);
            basis.facing = Norm(Sub(Mul(sp.right, sinYaw), Mul(sp.forward, cosYaw)), Mul(sp.forward, -1.0f));
            const Vec3 outward[2] = { basis.left, Mul(basis.left, -1.0f) };
            const PartInfo* armUpperImage[2] = { Valid(sp.Get(Part::UpperArmL)), Valid(sp.Get(Part::UpperArmR)) };
            const PartInfo* armLowerImage[2] = { Valid(sp.Get(Part::LowerArmL)), Valid(sp.Get(Part::LowerArmR)) };
            const PartInfo* legUpperImage[2] = { Valid(sp.Get(Part::UpperLegL)), Valid(sp.Get(Part::UpperLegR)) };
            const PartInfo* legLowerImage[2] = { Valid(sp.Get(Part::LowerLegL)), Valid(sp.Get(Part::LowerLegR)) };

            const PartInfo* torso = Valid(sp.Get(Part::Torso));
            const PartInfo* head = Valid(sp.Get(Part::Head));
            Vec3 torsoCentroid = torso ? torso->centroid : (head ? head->centroid : Make(0, 0, 0));

            if (st.frames == 1) {
                st.arms.optionToward = st.mappingToward;
                st.legs.optionToward = st.mappingToward;
            }
            TRACE(traceJson->BeginObject("basis"); traceJson->Num("yaw", st.yaw); traceJson->Num("cosYaw", cosYaw, 3); traceJson->Bool("facingSure", facingSure); traceJson->Bool("bodyTurning", bodyTurning);
                  traceJson->Vec("left", basis.left, 3); traceJson->Vec("facing", basis.facing, 3); traceJson->Vec("torsoCentroid", torsoCentroid); traceJson->EndObject());
            const SideResult arms = AssignSides(cfg, st, st.arms, armUpperImage, armLowerImage, torsoCentroid, facingSure, timeSeconds, traceJson, "sidesArms");
            const SideResult legs = AssignSides(cfg, st, st.legs, legUpperImage, legLowerImage, torsoCentroid, facingSure, timeSeconds, traceJson, "sidesLegs");
            {
                const bool armsSay = arms.any && st.arms.disagree >= cfg.framesToCorrectFacing;
                const bool legsSay = legs.any && st.legs.disagree >= cfg.framesToCorrectFacing;
                const bool armsNeutral = !arms.any;
                const bool legsNeutral = !legs.any;
                const bool armsInsist = arms.any && cfg.armsInsistFrames > 0 && st.arms.disagree >= cfg.armsInsistFrames;
                const bool flipNow = facingSure && ((armsSay && legsSay) || (armsSay && legsNeutral) || (legsSay && armsNeutral) || armsInsist);
                TRACE(traceJson->BeginObject("facingCorrection"); traceJson->Bool("facingSure", facingSure); traceJson->Bool("armsAny", arms.any); traceJson->Bool("legsAny", legs.any);
                      traceJson->Int("armsDisagree", st.arms.disagree); traceJson->Int("legsDisagree", st.legs.disagree); traceJson->Int("framesToCorrect", cfg.framesToCorrectFacing);
                      traceJson->Bool("armsSay", armsSay); traceJson->Bool("legsSay", legsSay); traceJson->Bool("armsInsist", armsInsist); traceJson->Bool("flipYaw180", flipNow);
                      traceJson->Str("reason", !flipNow ? "none" : (armsSay && legsSay) ? "arms and legs disagree" : (armsSay && legsNeutral) ? "arms disagree, legs not visible" : (legsSay && armsNeutral) ? "legs disagree, arms not visible" : "arms insist (long arm disagreement)");
                      traceJson->EndObject());
                if (flipNow) {
                    st.yaw += 180.0f;
                    st.mappingToward = !st.mappingToward;
                    if (cfg.swapStateOnFlip > 0) SwapSides(st, cfg.swapStateOnFlip == 1);
                    st.arms.optionToward = st.legs.optionToward = st.mappingToward;
                    st.arms.disagree = st.legs.disagree = 0;
                    st.turns.push_back({ timeSeconds, 180.0f, true });
                    if (st.turns.size() > 8) st.turns.erase(st.turns.begin());
                    st.facingLocked = true;
                }
            }

            const bool reliableFacing = facingSure && !st.turning;
            const Cam cam = MakeCam(frame);
            const bool haveColour = frame.color && frame.color->size() >= static_cast<size_t>(frame.width) * frame.height * 3;
            std::vector<CloudPoint> cloud;
            int stride = (frame.isKinectV2 ? 2 : 3) + level;
            float cloudBrightness = 128.0f;
            if (segmentation->width == frame.width && segmentation->height == frame.height &&
                segmentation->owner.size() == static_cast<size_t>(frame.width) * frame.height) {
                const uint8_t ownerCode = static_cast<uint8_t>(std::min(sp.id + 1, 255));
                for (int attempt = 0; attempt < 4; ++attempt) {
                    cloud.clear();
                    double luminance = 0.0;
                    int luminanceCount = 0;
                    for (int y = 0; y < frame.height; y += stride) {
                        for (int x = 0; x < frame.width; x += stride) {
                            const size_t pixel = static_cast<size_t>(y) * frame.width + x;
                            if (segmentation->owner[pixel] != ownerCode) continue;
                            const float d = frame.data[pixel];
                            if (!(d > 300.0f)) continue;
                            CloudPoint point;
                            point.px = x;
                            point.py = y;
                            point.pos = Make((x - cam.cx) * d / cam.fx, (y - cam.cy) * d / cam.fy, d);
                            point.label = segmentation->part[pixel];
                            if (haveColour) {
                                const size_t c = pixel * 3;
                                point.hasColour = true;
                                for (int k = 0; k < 3; ++k) point.rgb[k] = (*frame.color)[c + static_cast<size_t>(k)] / 255.0f;
                                luminance += 255.0f * (point.rgb[0] + point.rgb[1] + point.rgb[2]) / 3.0f;
                                ++luminanceCount;
                            }
                            cloud.push_back(point);
                        }
                    }
                    cloudBrightness = luminanceCount > 0 ? static_cast<float>(luminance / luminanceCount) : 128.0f;
                    if (cloud.size() <= 7000) break;
                    ++stride;
                }
                if (!cloud.empty()) {
                    const int gridW = (frame.width + stride - 1) / stride, gridH = (frame.height + stride - 1) / stride;
                    std::vector<int> cellToPoint(static_cast<size_t>(gridW) * gridH, -1);
                    for (size_t i = 0; i < cloud.size(); ++i) {
                        cellToPoint[static_cast<size_t>(cloud[i].py / stride) * gridW + cloud[i].px / stride] = static_cast<int>(i);
                    }
                    std::vector<char> reached(cloud.size(), 0);
                    std::vector<int> queue;
                    for (size_t i = 0; i < cloud.size(); ++i) {
                        if (cloud[i].label == static_cast<uint8_t>(Part::Torso) || cloud[i].label == static_cast<uint8_t>(Part::Head)) {
                            reached[i] = 1;
                            queue.push_back(static_cast<int>(i));
                        }
                    }
                    if (!queue.empty()) {
                        const int reachCells = 3;
                        for (size_t head = 0; head < queue.size(); ++head) {
                            const CloudPoint& from = cloud[static_cast<size_t>(queue[head])];
                            const int cx = from.px / stride, cy = from.py / stride;
                            const float step = 90.0f + 0.02f * from.pos.z;
                            for (int dy = -reachCells; dy <= reachCells; ++dy) {
                                for (int dx = -reachCells; dx <= reachCells; ++dx) {
                                    const int nx = cx + dx, ny = cy + dy;
                                    if (nx < 0 || ny < 0 || nx >= gridW || ny >= gridH) continue;
                                    const int other = cellToPoint[static_cast<size_t>(ny) * gridW + nx];
                                    if (other < 0 || reached[static_cast<size_t>(other)]) continue;
                                    if (std::fabs(cloud[static_cast<size_t>(other)].pos.z - from.pos.z) > step) continue;
                                    reached[static_cast<size_t>(other)] = 1;
                                    queue.push_back(other);
                                }
                            }
                        }
                        std::vector<CloudPoint> kept;
                        kept.reserve(cloud.size());
                        for (size_t i = 0; i < cloud.size(); ++i) if (reached[i]) kept.push_back(cloud[i]);
                        cloud.swap(kept);
                    }
                }
            }
#ifdef ONLYKINECT_TRACE
            if (traceJson) {
                int labelCounts[16] = {};
                for (const CloudPoint& c : cloud) if (c.label < 16) ++labelCounts[c.label];
                traceJson->BeginObject("cloud"); traceJson->Int("points", static_cast<long long>(cloud.size())); traceJson->Int("stride", stride); traceJson->Num("meanBrightness", cloudBrightness, 1); traceJson->Bool("haveColour", haveColour);
                traceJson->BeginArray("pointsPerDetectorPart[index = Part enum]");
                for (int i = 0; i < 16; ++i) traceJson->Int(nullptr, labelCounts[i]);
                traceJson->EndArray(); traceJson->EndObject();
            }
#endif
            std::array<Vec3, JointCount> raw;
            std::array<bool, JointCount> have;
            std::array<bool, JointCount> supportedNow;
            std::array<float, JointCount> quality;
            have.fill(false);
            supportedNow.fill(false);
            quality.fill(0.0f);
            std::array<Source, JointCount> sourceNow;
            std::array<int, JointCount> supportCount;
            std::array<float, JointCount> supportFraction, residualNow, agreementNow, holdSeconds, decayRate;
            sourceNow.fill(Source::None);
            supportCount.fill(0);
            supportFraction.fill(0.0f);
            residualNow.fill(0.0f);
            agreementNow.fill(-1.0f);
            holdSeconds.fill(cfg.inferredSeconds);
            decayRate.fill(1.0f);

            auto set = [&](JT joint, const Vec3& position, bool supported, float q) {
                raw[Index(joint)] = position;
                have[Index(joint)] = true;
                supportedNow[Index(joint)] = supported;
                quality[Index(joint)] = q;
                sourceNow[Index(joint)] = supported ? Source::Body : Source::Unseen;
            };
            auto previous = [&](JT joint) -> const PersonState::Filter& { return st.filters[Index(joint)]; };
            Vec3 spineBase = Make(0, 0, 0);
            Vec3 spineShoulder = Make(0, 0, 0);
            bool spineKnown = false;
            float torsoQuality = 0.5f;
            Vec3 torsoAxis = sp.up, torsoLeft = basis.left, torsoFacing = basis.facing;
            if (head) {
                const Vec3 headBody = IntoBody(head->centroid, cfg.headDepth * H);
                std::vector<const CloudPoint*> fitPoints;
                {
                    const bool coreKnown = cfg.torsoCoreFraction > 0.0f && previous(JT::SpineBase).initialised && previous(JT::SpineShoulder).initialised;
                    const Vec3 coreA = coreKnown ? previous(JT::SpineBase).position : Make(0, 0, 0);
                    const Vec3 coreB = coreKnown ? previous(JT::SpineShoulder).position : Make(0, 0, 0);
                    auto limbBefore = [&](const CloudPoint& point) {
                        const size_t pixel = static_cast<size_t>(point.py) * frame.width + point.px;
                        if (st.prevClass.size() <= pixel) return false;
                        const int before = static_cast<int>(st.prevClass[pixel]) - 1;
                        if (!(before >= ArmClass(0) && std::fabs(static_cast<float>(st.prevZ[pixel]) - point.pos.z) < 60.0f)) return false;
                        if (coreKnown && SegDist(point.pos, coreA, coreB) < cfg.torsoCoreFraction * H) return false;
                        return true;
                    };
                    size_t usable = 0;
                    for (const CloudPoint& point : cloud) if (point.label != static_cast<uint8_t>(Part::Head) && !limbBefore(point)) ++usable;
                    const size_t every = std::max<size_t>(1, usable / static_cast<size_t>(std::max(40, torsoPointLimit)));
                    size_t counter = 0;
                    for (const CloudPoint& point : cloud) {
                        if (point.label == static_cast<uint8_t>(Part::Head) || limbBefore(point)) continue;
                        if (counter++ % every == 0) fitPoints.push_back(&point);
                    }
                }
                TorsoFitResult prior;
                prior.pitch = st.torsoPitch; prior.roll = st.torsoRoll; prior.offsetLeft = st.torsoOffsetLeft; prior.offsetFacing = st.torsoOffsetFacing;
                const float torsoSigma = 28.0f * (frame.isKinectV2 ? 1.0f : 1.3f);
                TorsoFitResult fit;
                if (fitPoints.size() >= 40) {
                    const bool acquire = !st.torsoFitValid || st.torsoFitFraction < 0.30f;
                    fit = FitTorso(fitPoints, headBody, sp.up, basis.left, basis.facing, H, cfg, torsoSigma, st.torsoFitValid ? &prior : nullptr, acquire);
                    TorsoFitResult raw;
                    TorsoScore(fitPoints, headBody, sp.up, basis.left, basis.facing, H, cfg, torsoSigma, fit.pitch, fit.roll, fit.offsetLeft, fit.offsetFacing, nullptr, &raw);
                    float meanZ = 0.0f;
                    for (const CloudPoint* point : fitPoints) meanZ += point->pos.z;
                    meanZ = meanZ / static_cast<float>(fitPoints.size());
                    const float footprint = std::max(1.0f, (stride * meanZ / cam.fx) * (stride * meanZ / cam.fx));
                    const float sampled = static_cast<float>(fitPoints.size()) / static_cast<float>(std::max<size_t>(1, cloud.size()));
                    const float expected = std::max(8.0f, 0.30f * H * 0.20f * H / footprint * sampled);
                    st.torsoFitFraction = std::min(1.5f, raw.score / expected);
                    const bool wasValid = st.torsoFitValid;
                    const float move = std::fabs(fit.pitch - st.torsoPitch) + std::fabs(fit.roll - st.torsoRoll);
                    const float k = (wasValid && move < 0.12f) ? 0.35f : 1.0f;
                    st.torsoPitch = Lerp(st.torsoPitch, fit.pitch, k); st.torsoRoll = Lerp(st.torsoRoll, fit.roll, k);
                    st.torsoOffsetLeft = Lerp(st.torsoOffsetLeft, fit.offsetLeft, k); st.torsoOffsetFacing = Lerp(st.torsoOffsetFacing, fit.offsetFacing, k);
                    st.torsoFitValid = true;
                    TRACE(traceJson->BeginObject("torsoFit"); traceJson->Int("fitPoints", static_cast<long long>(fitPoints.size())); traceJson->Bool("acquire", acquire); traceJson->Bool("priorUsed", wasValid);
                          traceJson->Num("fitPitchRad", fit.pitch, 3); traceJson->Num("fitRollRad", fit.roll, 3); traceJson->Num("fitOffsetLeftMm", fit.offsetLeft, 1); traceJson->Num("fitOffsetFacingMm", fit.offsetFacing, 1);
                          traceJson->Num("rawScore", raw.score, 2); traceJson->Num("expectedScore", expected, 2); traceJson->Num("fitFraction", st.torsoFitFraction, 3); traceJson->Num("movedSinceLast", move, 3); traceJson->Num("blend", k, 2);
                          traceJson->Num("smoothedPitchRad", st.torsoPitch, 3); traceJson->Num("smoothedRollRad", st.torsoRoll, 3); traceJson->EndObject());
                    TorsoScore(fitPoints, headBody, sp.up, basis.left, basis.facing, H, cfg, torsoSigma, st.torsoPitch, st.torsoRoll,
                               st.torsoOffsetLeft, st.torsoOffsetFacing, nullptr, &fit);
                } else {
                    TorsoScore(fitPoints, headBody, sp.up, basis.left, basis.facing, H, cfg, torsoSigma, st.torsoPitch, st.torsoRoll,
                               st.torsoOffsetLeft, st.torsoOffsetFacing, nullptr, &fit);
                    st.torsoFitFraction = 0.0f;
                }
                torsoAxis = fit.axis; torsoLeft = fit.left; torsoFacing = fit.facing;
                auto spineAt = [&](float fraction) { return Sub(fit.anchor, Mul(fit.axis, (0.935f - fraction) * H)); };
                spineBase = spineAt(cfg.spineBaseHeight);
                spineShoulder = spineAt(cfg.spineShoulderHeight);
                const float q = 0.4f + 0.6f * std::min(1.0f, st.torsoFitFraction / 0.6f);
                torsoQuality = q;
                set(JT::SpineBase, spineBase, true, q);
                set(JT::SpineMid, spineAt(cfg.spineMidHeight), true, q);
                set(JT::SpineShoulder, spineShoulder, true, q);
                set(JT::Neck, spineAt(cfg.neckHeight), true, q);
                spineKnown = true;
                TRACE(traceJson->BeginObject("torsoOut"); traceJson->Vec("anchor", fit.anchor); traceJson->Vec("axis", fit.axis, 3); traceJson->Vec("left", fit.left, 3); traceJson->Vec("facing", fit.facing, 3);
                      traceJson->Num("score", fit.score, 2); traceJson->Num("quality", q, 3); traceJson->Vec("spineBase", spineBase); traceJson->Vec("spineShoulder", spineShoulder);
                      traceJson->Str("how", "SpineBase/Mid/Shoulder/Neck = anchor - axis * (0.935 - fraction) * H"); traceJson->EndObject());
            } else if (previous(JT::SpineBase).initialised && previous(JT::SpineShoulder).initialised) {
                spineBase = previous(JT::SpineBase).position;
                spineShoulder = previous(JT::SpineShoulder).position;
                spineKnown = true;
            }

            if (head) {
                set(JT::Head, IntoBody(head->centroid, cfg.headDepth * H), true,
                    std::min(1.0f, static_cast<float>(head->pointCount) / 40.0f) * 0.6f + 0.4f);
            } else if (spineKnown) {
                set(JT::Head, Add(spineShoulder, Mul(sp.up, (0.935f - cfg.spineShoulderHeight) * H)), false, 0.3f);
            }

            if (!spineKnown) {
                for (int j = 0; j < JointCount; ++j) {
                    FilterJoint(cfg, st.filters[static_cast<size_t>(j)], JointInput(), timeSeconds, dt);
                }
            } else {
                const float restRelax = 1.0f - std::exp(-dt / cfg.restPoseSeconds);
                Vec3 shoulder[2];
                Vec3 hip[2];
                for (int side = 0; side < 2; ++side) {
                    const float sign = side == 0 ? 1.0f : -1.0f;
                    shoulder[side] = Add(spineShoulder, Mul(torsoLeft, sign * cfg.shoulderHalfSpan * H));
                    hip[side] = Add(spineBase, Mul(torsoLeft, sign * cfg.hipHalfSpan * H));
                    set(kShoulder[side], shoulder[side], torso != nullptr, std::max(0.3f, torsoQuality) * 0.95f);
                    set(kHip[side], hip[side], torso != nullptr, std::max(0.3f, torsoQuality) * 0.9f);
                }
                TorsoSurface torsoModel;
                {
                    const Vec3 axisDir = Norm(Sub(spineShoulder, spineBase), basis.up);
                    torsoModel.valid = true;
                    torsoModel.axis = axisDir;
                    torsoModel.a = Sub(spineBase, Mul(axisDir, 0.05f * H));
                    torsoModel.b = spineShoulder;
                    torsoModel.length = Len(Sub(torsoModel.b, torsoModel.a));
                    torsoModel.left = torsoLeft;
                    torsoModel.facing = torsoFacing;
                    torsoModel.radiusLeft0 = 0.095f * H;
                    torsoModel.radiusLeft1 = 0.115f * H;
                    torsoModel.radiusFront = 0.062f * H;
                }
                float colourWeight[3] = { 0, 0, 0 };
                bool colourUsable = false;
                if (haveColour && cfg.colourWeight > 0.0f && cloudBrightness >= cfg.colourMinimumBrightness &&
                    cloudBrightness <= cfg.colourMaximumBrightness) {
                    std::vector<int> groups[3];
                    for (size_t i = 0; i < cloud.size(); ++i) {
                        const uint8_t label = cloud[i].label;
                        if (label == static_cast<uint8_t>(Part::Torso)) groups[0].push_back(static_cast<int>(i));
                        else if (label >= static_cast<uint8_t>(Part::UpperArmL) && label <= static_cast<uint8_t>(Part::LowerArmR)) groups[1].push_back(static_cast<int>(i));
                        else if (label >= static_cast<uint8_t>(Part::UpperLegL) && label <= static_cast<uint8_t>(Part::LowerLegR)) groups[2].push_back(static_cast<int>(i));
                    }
                    for (int k = 0; k < 3; ++k) {
                        if (st.colourValid[k]) continue;
                        if (MeanColour(cloud, groups[k], st.colour[k])) st.colourValid[k] = true;
                    }
                    for (int k = 0; k < 3; ++k) {
                        if (!st.colourValid[k]) continue;
                        float separation = 1e9f;
                        for (int j = 0; j < 3; ++j) {
                            if (j == k || !st.colourValid[j]) continue;
                            const float dr = st.colour[k][0] - st.colour[j][0], dg = st.colour[k][1] - st.colour[j][1], db = st.colour[k][2] - st.colour[j][2];
                            separation = std::min(separation, std::sqrt(dr * dr + dg * dg + db * db));
                        }
                        if (separation < 1e8f) colourWeight[k] = cfg.colourWeight * std::clamp((separation - 0.06f) / 0.14f, 0.0f, 1.0f);
                        if (colourWeight[k] > 0.05f) colourUsable = true;
                    }
                }
                TRACE(traceJson->BeginObject("colour"); traceJson->Bool("usable", colourUsable); traceJson->Floats("weightTorsoArmsLegs", colourWeight, 3, 3);
                      traceJson->Bool("valid0", st.colourValid[0]); traceJson->Bool("valid1", st.colourValid[1]); traceJson->Bool("valid2", st.colourValid[2]); traceJson->EndObject());
                auto colourCost = [&](const CloudPoint& point, int classIndex) {
                    const int k = classIndex == kTorsoClass ? 0 : (classIndex <= ArmClass(1) ? 1 : 2);
                    if (!point.hasColour || !st.colourValid[k] || colourWeight[k] <= 0.05f) return 0.0f;
                    const float dr = point.rgb[0] - st.colour[k][0], dg = point.rgb[1] - st.colour[k][1], db = point.rgb[2] - st.colour[k][2];
                    const float d = std::sqrt(dr * dr + dg * dg + db * db) / 0.12f;
                    return colourWeight[k] * std::min(6.0f, d * d);
                };
                if (cfg.learnArmLength && st.armReach.size() >= 150) {
                    std::vector<float> sorted = st.armReach;
                    std::sort(sorted.begin(), sorted.end());
                    const float target = std::clamp(sorted[static_cast<size_t>(static_cast<float>(sorted.size() - 1) * 0.95f)] / cfg.armReachBias, cfg.armScaleMin, cfg.armScaleMax);
                    st.armScale += cfg.armScaleRate * (target - st.armScale);
                }
                const float armScale = st.armScale;
                TRACE(traceJson->BeginObject("armScale"); traceJson->Num("scale", armScale, 4); traceJson->Int("reachSamples", static_cast<long long>(st.armReach.size())); traceJson->EndObject());
                struct LimbRun {
                    LimbSpec spec;
                    bool arm = false;
                    int side = 0;
                    int cls = 0;
                    PersonState::LimbMemory* memory = nullptr;
                    PersonState::LimbTrack* track = nullptr;
                    const PartInfo* seedUpper = nullptr;
                    const PartInfo* seedLower = nullptr;
                    Vec3 d1, d2, root;
                    std::vector<int> points;
                    int count[2] = { 0, 0 };
                    float fraction[2] = { 0, 0 };
                    float coverage[2] = { 0, 0 };
                    float residual[2] = { 0, 0 };
                    float colourAgree = -1.0f;
                    bool observed[2] = { false, false };
                    Vis vis[2] = { Vis::Unknown, Vis::Unknown };
                    Source source[2] = { Source::Unseen, Source::Unseen };
                    float quality[2] = { 0, 0 };
                    float fitCost = 0.0f;
#ifdef ONLYKINECT_TRACE
                    TraceJson trace;
                    TraceJson fitsTrace;
#endif
                };
                LimbRun runs[4];
#ifdef ONLYKINECT_TRACE
                struct LimbTraceEmit {
                    TraceJson* json; LimbRun* limbs;
                    ~LimbTraceEmit() {
                        if (!json) return;
                        json->BeginArray("limbs");
                        for (int i = 0; i < 4; ++i) { limbs[i].fitsTrace.EndArray(); limbs[i].trace.Raw("fits", limbs[i].fitsTrace.Take()); limbs[i].trace.EndObject(); json->Raw(nullptr, limbs[i].trace.Take()); }
                        json->EndArray();
                    }
                } limbTraceEmit{ traceJson, runs };
                if (traceJson) for (LimbRun& r : runs) { r.trace.BeginObject(); r.fitsTrace.BeginArray(); }
#endif
                FitEnv env;
                env.frame = &frame;
                env.cam = cam;
                env.cfg = &cfg;
                env.sigma = cfg.assignSigmaMm * (frame.isKinectV2 ? 1.0f : 1.35f);

                auto advance = [&](const PersonState::BodyDirection& direction, const PersonState::Rate& rate) {
                    PersonState::BodyDirection d = direction;
                    const float k = dt * cfg.motionPredictionDamping;
                    d.outward += rate.outward * k;
                    d.facing += rate.facing * k;
                    d.down += rate.down * k;
                    const float l = std::sqrt(d.outward * d.outward + d.facing * d.facing + d.down * d.down);
                    if (l > 1e-6f) { d.outward /= l; d.facing /= l; d.down /= l; }
                    return d;
                };

                for (int index = 0; index < 4; ++index) {
                    LimbRun& run = runs[index];
                    run.arm = index < 2;
                    run.side = index & 1;
                    run.cls = run.arm ? ArmClass(run.side) : LegClass(run.side);
                    run.memory = run.arm ? &st.armMemory[run.side] : &st.legMemory[run.side];
                    run.track = run.arm ? &st.armTrack[run.side] : &st.legTrack[run.side];
                    const SideResult& sides = run.arm ? arms : legs;
                    run.seedUpper = sides.upper[run.side];
                    run.seedLower = sides.lower[run.side];
                    run.root = run.arm ? shoulder[run.side] : hip[run.side];

                    LimbSpec& spec = run.spec;
                    spec.root = run.root;
                    spec.L1 = (run.arm ? cfg.upperArm * armScale : cfg.thigh) * H;
                    spec.L2 = (run.arm ? cfg.foreArm * armScale : cfg.shin) * H;
                    spec.tipExtra = (run.arm ? cfg.handTip * armScale : 0.040f) * H;
                    spec.r1 = (run.arm ? 0.024f : 0.042f) * H;
                    spec.r2 = (run.arm ? 0.021f : 0.031f) * H;
                    spec.maxBendDegrees = run.arm ? Humanoid::JointConstraintFor(JT::ElbowLeft).flexExt.maxDegrees
                                                  : Humanoid::JointConstraintFor(JT::KneeLeft).flexExt.maxDegrees;
                    spec.knee = !run.arm;
                    spec.outward = outward[run.side];
                    spec.legHingeWeight = (!run.arm && reliableFacing) ? cfg.legHingeWeight : 0.0f;
                    spec.facingReliable = reliableFacing;
                    spec.facing = basis.facing;
                    spec.down = basis.down;
                    spec.up = sp.up;
                    spec.heightOffset = groundOffset;
                    spec.minimumTipHeight = run.arm ? -1e9f : 0.0f;
                    spec.torso = &torsoModel;
                    spec.avoidTorso = run.arm;
                    if (run.arm && cfg.legAvoidWeight > 0.0f) {
                        static const JT chain[2][3] = { { JT::HipLeft, JT::KneeLeft, JT::AnkleLeft }, { JT::HipRight, JT::KneeRight, JT::AnkleRight } };
                        spec.legSegments = 0;
                        for (int legSide = 0; legSide < 2; ++legSide) {
                            for (int bone = 0; bone < 2; ++bone) {
                                const PersonState::Filter& a = st.filters[Index(chain[legSide][bone])];
                                const PersonState::Filter& b = st.filters[Index(chain[legSide][bone + 1])];
                                if (!a.initialised || !b.initialised) continue;
                                spec.legA[spec.legSegments] = a.position;
                                spec.legB[spec.legSegments] = b.position;
                                ++spec.legSegments;
                            }
                        }
                        spec.legAvoidMm = cfg.legAvoidRadius * H;
                    }
                    spec.d1Pred = FromBody(advance(run.memory->upper, run.track->rate[0]), outward[run.side], basis);
                    spec.freePenalty = run.arm ? cfg.armFreePenalty : 2.5f;
                    spec.cls = run.cls;
                    spec.competitiveMargin = run.arm ? cfg.armCompetitiveMargin : 0.0f;
                    if (run.arm && cfg.armRestWeight > 0.0f) {
                        PersonState::BodyDirection rest;
                        rest.outward = 0.12f; rest.facing = 0.0f; rest.down = 0.99f;
                        spec.d1Rest = FromBody(rest, outward[run.side], basis);
                        spec.d2Rest = spec.d1Rest;
                        spec.restWeight = cfg.armRestWeight;
                    }
                    spec.d2Pred = FromBody(advance(run.memory->lower, run.track->rate[1]), outward[run.side], basis);
                    run.d1 = spec.d1Pred;
                    run.d2 = spec.d2Pred;
#ifdef ONLYKINECT_TRACE
                    if (traceJson) {
                        TraceJson& t = run.trace;
                        t.Str("limb", run.arm ? (run.side == 0 ? "arm of label LEFT" : "arm of label RIGHT") : (run.side == 0 ? "leg of label LEFT" : "leg of label RIGHT"));
                        t.BeginObject("setup");
                        t.Vec("root", run.root); t.Num("upperLengthMm", spec.L1, 1); t.Num("lowerLengthMm", spec.L2, 1); t.Num("tipExtraMm", spec.tipExtra, 1); t.Num("radius1Mm", spec.r1, 1); t.Num("radius2Mm", spec.r2, 1);
                        t.Num("maxBendDeg", spec.maxBendDegrees, 0); t.Vec("outwardAxis", spec.outward, 3); t.Vec("predictedUpperDir", spec.d1Pred, 3); t.Vec("predictedLowerDir", spec.d2Pred, 3);
                        t.Bool("facingReliable", spec.facingReliable); t.Num("freePenalty", spec.freePenalty, 1); t.Num("competitiveMargin", spec.competitiveMargin, 1); t.Int("legSegmentsAvoided", spec.legSegments);
                        t.Int("seedUpperPoints", run.seedUpper ? run.seedUpper->pointCount : 0); t.Int("seedLowerPoints", run.seedLower ? run.seedLower->pointCount : 0);
                        t.BeginObject("memoryBodyDir[outward,facing,down]"); t.Floats("upper", &run.memory->upper.outward, 3, 3); t.Floats("lower", &run.memory->lower.outward, 3, 3); t.EndObject();
                        t.EndObject();
                    }
#endif
                }
                auto personSide = [&](int imageSide, bool arm) {
                    const bool toward = arm ? st.arms.optionToward : st.legs.optionToward;
                    return toward ? (imageSide == 1 ? 0 : 1) : imageSide;
                };

                const float stickyBonus = 0.5f;
                int dbgHinted[kClassCount] = {}, dbgForced[kClassCount] = {};
                auto assign = [&](int iteration) {
                    for (int c = 0; c < kClassCount; ++c) { dbgHinted[c] = 0; dbgForced[c] = 0; }
                    struct Capsules { Vec3 e, tip; };
                    Capsules caps[4];
                    for (int i = 0; i < 4; ++i) {
                        caps[i].e = Add(runs[i].root, Mul(runs[i].d1, runs[i].spec.L1));
                        caps[i].tip = Add(caps[i].e, Mul(runs[i].d2, runs[i].spec.L2 + runs[i].spec.tipExtra));
                    }
                    for (CloudPoint& point : cloud) {
                        if (point.label == static_cast<uint8_t>(Part::Head)) { point.cls = kHeadClass; continue; }
                        const float h = Dot(sp.up, point.pos) + groundOffset;

                        float best = 1e9f, second = 1e9f;
                        int bestClass = kNone, secondClass = kNone;
                        int hintedType = 0;
                        int hintedClass = kNone;
                        {
                            const uint8_t label = point.label;
                            if (label == static_cast<uint8_t>(Part::Torso)) { hintedType = 1; hintedClass = kTorsoClass; }
                            else if (label >= static_cast<uint8_t>(Part::UpperArmL) && label <= static_cast<uint8_t>(Part::LowerArmR)) {
                                hintedType = 2;
                                hintedClass = ArmClass(personSide((label - static_cast<uint8_t>(Part::UpperArmL)) / 2, true));
                            } else if (label >= static_cast<uint8_t>(Part::UpperLegL) && label <= static_cast<uint8_t>(Part::LowerLegR)) {
                                hintedType = 3;
                                hintedClass = LegClass(personSide((label - static_cast<uint8_t>(Part::UpperLegL)) / 2, false));
                            }
                        }
                        float classCost[kClassCount];
                        for (float& c : classCost) c = 1e9f;
                        auto consider = [&](int classIndex, float cost) {
                            if (hintedClass == classIndex) cost -= (iteration == 0 ? 1.0f : 0.9f);
                            const size_t pixel = static_cast<size_t>(point.py) * frame.width + point.px;
                            if (st.prevClass.size() > pixel && st.prevClass[pixel] == classIndex + 1 &&
                                std::fabs(static_cast<float>(st.prevZ[pixel]) - point.pos.z) < 35.0f) cost -= stickyBonus;
                            cost += colourCost(point, classIndex);
                            classCost[classIndex] = cost;
                            if (cost < best) { second = best; secondClass = bestClass; best = cost; bestClass = classIndex; }
                            else if (cost < second) { second = cost; secondClass = classIndex; }
                        };

                        const float rT = torsoModel.Residual(point.pos) / env.sigma;
                        consider(kTorsoClass, rT * rT);
                        for (int i = 0; i < 4; ++i) {
                            const LimbRun& run = runs[i];
                            const float r1 = std::fabs(SegDist(point.pos, run.root, caps[i].e) - run.spec.r1);
                            const float r2 = std::fabs(SegDist(point.pos, caps[i].e, caps[i].tip) - run.spec.r2);
                            const float x = std::min(r1, r2) / env.sigma;
                            float cost = x * x;
                            if (run.arm && h < 0.10f * H) cost += 3.0f;
                            if (!run.arm && h > 0.62f * H) cost += 3.0f;
                            consider(run.cls, cost);
                        }
                        point.bestCost = best;
                        point.secondCost = second;
                        point.secondCls = secondClass;
                        const float limit = iteration == 0 ? 1e9f : (iteration == 1 ? cfg.outlierCost * 1.6f : cfg.outlierCost);
                        point.cls = best > limit ? kNone : bestClass;
                        if (iteration == 0 && hintedType >= 2) {
                            const int other = hintedClass == ArmClass(0) ? ArmClass(1) : (hintedClass == ArmClass(1) ? ArmClass(0)
                                              : (hintedClass == LegClass(0) ? LegClass(1) : LegClass(0)));
                            point.cls = classCost[other] + 8.0f < classCost[hintedClass] ? other : hintedClass;
                            ++dbgHinted[hintedClass];
                            if (point.cls == hintedClass && classCost[kTorsoClass] + 2.0f < classCost[hintedClass]) ++dbgForced[hintedClass];
                        }
                    }
                };
                auto recover = [&](bool growOnly) {
                    const int stepPx = stride;
                    const int gridW = (frame.width + stepPx - 1) / stepPx, gridH = (frame.height + stepPx - 1) / stepPx;
                    const size_t gridCount = static_cast<size_t>(gridW) * gridH;
                    float spineTiltCos = 1.0f;
                    {
                        const PersonState::Filter& hipF = st.filters[Index(JT::SpineBase)];
                        const PersonState::Filter& neckF = st.filters[Index(JT::Neck)];
                        if (hipF.initialised && neckF.initialised) {
                            const Vec3 spineVec = Sub(neckF.position, hipF.position);
                            const float spineLen = Len(spineVec);
                            if (spineLen > 100.0f) spineTiltCos = Dot(spineVec, sp.up) / spineLen;
                        }
                    }
                    for (int i = 0; i < 4; ++i) {
                        LimbRun& run = runs[i];
                        if (run.points.empty() || (growOnly && !run.arm)) continue;
                        const Vec3 e = Add(run.root, Mul(run.d1, run.spec.L1));
                        const Vec3 tip = Add(e, Mul(run.d2, run.spec.L2 + run.spec.tipExtra));
                        const float reach = (run.spec.L1 + run.spec.L2 + run.spec.tipExtra) * cfg.recoverGrowReach;
                        std::vector<float> markedZ(gridCount, 0.0f);
                        std::vector<int> queue;
                        std::vector<uint8_t> hops(gridCount, 0);
                        queue.reserve(256);
                        for (const int index : run.points) {
                            const CloudPoint& point = cloud[static_cast<size_t>(index)];
                            const int cell = (point.py / stepPx) * gridW + point.px / stepPx;
                            if (cell < 0 || static_cast<size_t>(cell) >= gridCount || markedZ[static_cast<size_t>(cell)] > 0.0f) continue;
                            markedZ[static_cast<size_t>(cell)] = point.pos.z;
                            queue.push_back(cell);
                        }
                        bool growThisArm = false;
                        if (run.arm && cfg.recoverGrowReach > 0.0f && spineTiltCos > cfg.recoverGrowMinLeanCos) {
                            size_t onForearm = 0;
                            for (const int index : run.points) {
                                const Vec3& q = cloud[static_cast<size_t>(index)].pos;
                                if (std::fabs(SegDist(q, e, tip) - run.spec.r2) < std::fabs(SegDist(q, run.root, e) - run.spec.r1)) ++onForearm;
                            }
                            growThisArm = static_cast<float>(onForearm) < cfg.recoverGrowForearmShare * static_cast<float>(run.points.size());
                        }
                        int added = 0;
                        const int maxAdded = cfg.recoverGrowMaxPoints;
                        for (size_t head = 0; head < queue.size() && added < maxAdded; ++head) {
                            const int cell = queue[head];
                            const int cy = cell / gridW, cx = cell % gridW;
                            const float fromZ = markedZ[static_cast<size_t>(cell)];
                            for (int dy = -1; dy <= 1; ++dy) {
                                for (int dx = -1; dx <= 1; ++dx) {
                                    if (dx == 0 && dy == 0) continue;
                                    const int nx = cx + dx, ny = cy + dy;
                                    if (nx < 0 || ny < 0 || nx >= gridW || ny >= gridH) continue;
                                    const size_t key = static_cast<size_t>(ny) * gridW + nx;
                                    if (markedZ[key] > 0.0f) continue;
                                    const int x = nx * stepPx, y = ny * stepPx;
                                    if (x >= frame.width || y >= frame.height) continue;
                                    const size_t pixel = static_cast<size_t>(y) * frame.width + x;
                                    if (segmentation->owner[pixel] != 0) continue;
                                    const float d = frame.data[pixel];
                                    if (!(d > 300.0f)) continue;
                                    Vec3 position = Make((x - cam.cx) * d / cam.fx, (y - cam.cy) * d / cam.fy, d);
                                    if (Dot(sp.up, position) + groundOffset < 40.0f) continue;
                                    const float r1 = std::fabs(SegDist(position, run.root, e) - run.spec.r1);
                                    const float r2 = std::fabs(SegDist(position, e, tip) - run.spec.r2);
                                    const int hop = hops[static_cast<size_t>(cell)] + 1;
                                    bool take = !growOnly && hop <= 2 && std::min(r1, r2) <= cfg.recoverRadiusMm;
                                    if (!take && growThisArm) {
                                        const float step = cfg.recoverGrowStepMm + 0.02f * fromZ;
                                        if (std::fabs(d - fromZ) <= step && Len(Sub(position, run.root)) <= reach) {
                                            float radial = 2.0f, along = 0.5f;
                                            torsoModel.Residual(position, &radial, &along);
                                            take = radial >= 1.10f && Dot(sp.up, position) + groundOffset > 0.10f * H;
                                            for (int other = 0; take && other < 4; ++other) {
                                                if (other == i) continue;
                                                const LimbRun& o = runs[other];
                                                const Vec3 oe = Add(o.root, Mul(o.d1, o.spec.L1));
                                                const Vec3 ot = Add(oe, Mul(o.d2, o.spec.L2));
                                                if (SegDist(position, o.root, oe) <= o.spec.r1 + 45.0f || SegDist(position, oe, ot) <= o.spec.r2 + 45.0f) take = false;
                                            }
                                        }
                                    }
                                    if (!take) continue;
                                    markedZ[key] = d;
                                    hops[key] = static_cast<uint8_t>(std::min(hop, 250));
                                    queue.push_back(static_cast<int>(key));
                                    CloudPoint point;
                                    point.px = x; point.py = y;
                                    point.pos = position;
                                    point.cls = run.cls;
                                    point.recovered = true;
                                    if (haveColour) {
                                        const size_t c = pixel * 3;
                                        point.hasColour = true;
                                        for (int k = 0; k < 3; ++k) point.rgb[k] = (*frame.color)[c + static_cast<size_t>(k)] / 255.0f;
                                    }
                                    cloud.push_back(point);
                                    run.points.push_back(static_cast<int>(cloud.size() - 1));
                                    if (++added >= maxAdded) break;
                                }
                                if (added >= maxAdded) break;
                            }
                        }
                        TRACE(run.trace.BeginObject(growOnly ? "recoverGrowOnly" : "recover"); run.trace.Int("limbPointsBefore", static_cast<long long>(run.points.size()) - added); run.trace.Bool("growThisArm", growThisArm);
                              run.trace.Int("pointsTakenBack", added); run.trace.Num("reachMm", reach, 0); run.trace.EndObject());
                    }
                };

                auto gatherPoints = [&]() {
                    for (LimbRun& run : runs) run.points.clear();
                    for (size_t i = 0; i < cloud.size(); ++i) {
                        for (LimbRun& run : runs) {
                            if (cloud[i].cls == run.cls) { run.points.push_back(static_cast<int>(i)); break; }
                        }
                    }
                    if (cfg.armOverloadPoints > 0) {
                        for (LimbRun& run : runs) {
                            if (!run.arm || !run.track || run.track->healthy || static_cast<int>(run.points.size()) <= cfg.armOverloadPoints) continue;
                            std::vector<int> kept;
                            kept.reserve(run.points.size());
                            for (const int index : run.points) if (torsoModel.Residual(cloud[static_cast<size_t>(index)].pos) / env.sigma > cfg.armOverloadTorsoResidual) kept.push_back(index);
                            if (static_cast<int>(kept.size()) >= 60) run.points.swap(kept);
                        }
                    }
                };
#ifdef ONLYKINECT_TRACE
                auto traceAssign = [&](const char* name, int iteration) {
                    if (!traceJson) return;
                    int head = 0, torsoN = 0, none = 0, arm[2] = {}, leg[2] = {}, recoveredN = 0;
                    double armCost[2] = {}, torsoCost = 0.0;
                    for (const CloudPoint& c : cloud) {
                        if (c.recovered) ++recoveredN;
                        if (c.cls == kHeadClass) ++head; else if (c.cls == kTorsoClass) { ++torsoN; torsoCost += c.bestCost; } else if (c.cls == kNone) ++none;
                        else if (c.cls == ArmClass(0)) { ++arm[0]; armCost[0] += c.bestCost; } else if (c.cls == ArmClass(1)) { ++arm[1]; armCost[1] += c.bestCost; }
                        else if (c.cls == LegClass(0)) ++leg[0]; else if (c.cls == LegClass(1)) ++leg[1];
                    }
                    traceJson->BeginObject(name); traceJson->Int("iteration", iteration); traceJson->Int("cloud", static_cast<long long>(cloud.size())); traceJson->Int("head", head); traceJson->Int("torso", torsoN); traceJson->Int("armLeft", arm[0]); traceJson->Int("armRight", arm[1]);
                    traceJson->Int("legLeft", leg[0]); traceJson->Int("legRight", leg[1]); traceJson->Int("unexplained", none); traceJson->Int("recoveredFromOutsidePerson", recoveredN);
                    traceJson->Int("detectorLabelledArmLeft", dbgHinted[ArmClass(0)]); traceJson->Int("detectorLabelledArmRight", dbgHinted[ArmClass(1)]); traceJson->Int("labelForcedOverTorsoArmLeft", dbgForced[ArmClass(0)]); traceJson->Int("labelForcedOverTorsoArmRight", dbgForced[ArmClass(1)]);
                    traceJson->Num("meanCostTorso", torsoN ? torsoCost / torsoN : 0.0, 2); traceJson->Num("meanCostArmLeft", arm[0] ? armCost[0] / arm[0] : 0.0, 2); traceJson->Num("meanCostArmRight", arm[1] ? armCost[1] / arm[1] : 0.0, 2);
                    traceJson->EndObject();
                };
#endif

                auto fitLimb = [&](LimbRun& run, int iteration, bool fast) {
                    std::vector<const CloudPoint*> pointers;
                    const size_t full = run.points.size();
                    const size_t every = std::max<size_t>(1, full / static_cast<size_t>(std::max(20, fitPointLimit)));
                    for (size_t k = 0; k < full; k += every) {
                        const CloudPoint& candidate = cloud[static_cast<size_t>(run.points[k])];
                        if (!run.arm && Dot(sp.up, candidate.pos) + groundOffset < 0.06f * H) continue;
                        pointers.push_back(&candidate);
                    }
                    struct Start { Vec3 d1, d2; float step; const char* name = ""; };
                    std::vector<Start> starts;
                    // run.d1/d2 were initialized from spec.d1Pred/d2Pred above,
                    // so a separate "predicted" start repeated the same full-path search.
                    starts.push_back({ run.d1, run.d2, fast ? 7.0f : 14.0f, "current" });
                    if (iteration == 0) {
                        Vec3 s1 = run.d1, s2 = run.d2;
                        bool have = false;
                        if (run.seedUpper) {
                            const Vec3 center = IntoBody(run.seedUpper->centroid, (run.arm ? cfg.upperArmDepth : cfg.thighDepth) * H);
                            Vec3 axis = run.seedUpper->axis;
                            if (Dot(axis, Sub(center, run.root)) < 0.0f) axis = Mul(axis, -1.0f);
                            s1 = Norm(Add(Mul(axis, 0.5f), Mul(Norm(Sub(center, run.root), axis), 0.5f)), axis);
                            have = true;
                        }
                        if (run.seedLower) {
                            const Vec3 elbow = Add(run.root, Mul(s1, run.spec.L1));
                            const Vec3 center = IntoBody(run.seedLower->centroid, (run.arm ? cfg.foreArmDepth : cfg.shinDepth) * H);
                            Vec3 axis = run.seedLower->axis;
                            if (Dot(axis, Sub(center, elbow)) < 0.0f) axis = Mul(axis, -1.0f);
                            s2 = Norm(Add(Mul(axis, 0.5f), Mul(Norm(Sub(center, elbow), axis), 0.5f)), axis);
                            have = true;
                        }
                        if (have) starts.push_back({ s1, s2, 18.0f, "detectorParts" });
                    }
                    if (full >= 8 && !fast && !pointers.empty()) {
                        std::vector<float> reach;
                        reach.reserve(pointers.size());
                        for (const CloudPoint* p : pointers) reach.push_back(Len(Sub(p->pos, run.root)));
                        std::sort(reach.begin(), reach.end());
                        const float wanted = reach[std::min(reach.size() - 1, static_cast<size_t>(static_cast<float>(reach.size()) * 0.9f))];
                        Vec3 sum = Make(0, 0, 0);
                        int count = 0;
                        for (const CloudPoint* p : pointers) {
                            if (Len(Sub(p->pos, run.root)) >= wanted) { sum = Add(sum, p->pos); ++count; }
                        }
                        if (count > 0) {
                            const Vec3 far = Mul(sum, 1.0f / count);
                            const Vec3 toward = Norm(Sub(IntoBody(far, run.spec.r2), run.root), run.d1);
                            starts.push_back({ toward, toward, 18.0f, "towardFarPoints" });
                        }
                    }
                    if (iteration == 0) starts.push_back({ basis.down, basis.down, 18.0f, "hangingDown" });
                    float tiltCosNow = 1.0f;
                    {
                        const PersonState::Filter& hipF = st.filters[Index(JT::SpineBase)];
                        const PersonState::Filter& neckF = st.filters[Index(JT::Neck)];
                        if (hipF.initialised && neckF.initialised) {
                            const Vec3 spineVec = Sub(neckF.position, hipF.position);
                            const float spineLen = Len(spineVec);
                            if (spineLen > 100.0f) tiltCosNow = Dot(spineVec, sp.up) / spineLen;
                        }
                    }
                    if (run.arm && cfg.armLastGoodStart && tiltCosNow < cfg.armLastGoodMaxTiltCos && iteration == 0 && run.track && timeSeconds - run.track->goodTime < cfg.armLastGoodSeconds && run.track->goodTime > 0.0) {
                        const Vec3 gu = FromBody(run.track->goodUpper, outward[run.side], basis), gl = FromBody(run.track->goodLower, outward[run.side], basis);
                        starts.push_back({ gu, gl, 14.0f, "lastGood" });
                    }
                    if (run.arm && !fast && cfg.armOutStarts) {
                        const Vec3 o = outward[run.side];
                        for (const float a : { 0.0f, 50.0f, -50.0f }) {
                            const float r = a * kRad;
                            const Vec3 d = Norm(Add(Mul(o, std::cos(r)), Mul(basis.down, std::sin(r))), o);
                            starts.push_back({ d, d, 18.0f, a == 0.0f ? "outHorizontal" : (a > 0.0f ? "outDown50" : "outUp50") });
                        }
                    }

                    float bestCost = 1e30f;
                    float rawBestCost = 1e30f;
                    Vec3 rawBestTipRel = Make(0, 0, 0);
                    bool rawBestFar = false;
                    Vec3 best1 = run.d1, best2 = run.d2;
#ifdef ONLYKINECT_TRACE
                    TraceJson* ft = traceJson ? &run.fitsTrace : nullptr;
                    if (ft) {
                        ft->BeginObject(); ft->Int("iteration", iteration); ft->Bool("fastPath", fast); ft->Int("pointsAssigned", static_cast<long long>(full)); ft->Int("pointsSampled", static_cast<long long>(pointers.size())); ft->Int("sampleEvery", static_cast<long long>(every));
                        ft->BeginArray("starts[each: local search from this pose, coordinate descent on the two bone directions with halving angle steps]");
                    }
                    int traceBestStart = -1, traceStartIndex = 0;
#endif
                    for (const Start& start : starts) {
                        Vec3 a = start.d1, b = start.d2;
#ifdef ONLYKINECT_TRACE
                        const Vec3 a0 = a, b0 = b;
                        const float cost0 = ft ? LimbCost(env, run.spec, pointers, full, a0, b0) : 0.0f;
#endif
                        float cost = SearchLimb(env, run.spec, pointers, full, a, b, start.step);
                        if (run.arm && cfg.armJumpPenalty > 0.0f) {
                            const Vec3 predictedTip = Add(Add(run.root, Mul(run.spec.d1Pred, run.spec.L1)), Mul(run.spec.d2Pred, run.spec.L2 + run.spec.tipExtra));
                            const Vec3 candidateTip = Add(Add(run.root, Mul(a, run.spec.L1)), Mul(b, run.spec.L2 + run.spec.tipExtra));
                            if (cost < rawBestCost) { rawBestCost = cost; rawBestTipRel = Sub(candidateTip, run.root); rawBestFar = Len(Sub(candidateTip, predictedTip)) > cfg.armJumpFreeMm; }
                            const float fade = run.track ? std::max(0.0f, 1.0f - static_cast<float>(std::max(0, run.track->farRun - 2)) / static_cast<float>(std::max(1, cfg.armJumpFadeFrames))) : 1.0f;
                            const bool sameFarPlace = run.track && run.track->farRun > 0 && Len(Sub(Sub(candidateTip, run.root), run.track->farTipRel)) < 160.0f;
                            cost += cfg.armJumpPenalty * (sameFarPlace ? fade : 1.0f) * std::max(0.0f, Len(Sub(candidateTip, predictedTip)) - cfg.armJumpFreeMm) / 100.0f;
                        }
                        if (cost < bestCost) { bestCost = cost; best1 = a; best2 = b; TRACE(traceBestStart = traceStartIndex); }
#ifdef ONLYKINECT_TRACE
                        if (ft) {
                            const Vec3 e0 = Add(run.root, Mul(a0, run.spec.L1)), t0 = Add(e0, Mul(b0, run.spec.L2 + run.spec.tipExtra));
                            const Vec3 e1 = Add(run.root, Mul(a, run.spec.L1)), t1 = Add(e1, Mul(b, run.spec.L2 + run.spec.tipExtra));
                            ft->BeginObject(); ft->Str("name", start.name); ft->Num("stepDeg", start.step, 0); ft->Num("costAtStart", cost0, 1); ft->Num("costAfterSearch", cost, 1);
                            ft->Vec("startElbow", e0, 0); ft->Vec("startTip", t0, 0); ft->Vec("endElbow", e1, 0); ft->Vec("endTip", t1, 0); ft->EndObject();
                            ++traceStartIndex;
                        }
#endif
                    }
                    if (run.arm && cfg.armJumpPenalty > 0.0f && run.track && iteration == 0) {
                        if (rawBestFar) {
                            run.track->farRun = (run.track->farRun > 0 && Len(Sub(rawBestTipRel, run.track->farTipRel)) < 160.0f) ? run.track->farRun + 1 : 1;
                            run.track->farTipRel = rawBestTipRel;
                        } else {
                            run.track->farRun = 0;
                        }
                    }
                    run.d1 = best1;
                    run.d2 = best2;
                    run.fitCost = bestCost;
#ifdef ONLYKINECT_TRACE
                    if (ft) {
                        ft->EndArray();
                        LimbCostParts parts;
                        LimbCost(env, run.spec, pointers, full, best1, best2, &parts);
                        const Vec3 e = Add(run.root, Mul(best1, run.spec.L1)), tp = Add(e, Mul(best2, run.spec.L2 + run.spec.tipExtra));
                        ft->Int("chosenStart", traceBestStart); ft->Num("chosenCost", bestCost, 2); ft->Vec("elbow", e, 0); ft->Vec("tip", tp, 0); ft->Vec("upperDir", best1, 3); ft->Vec("lowerDir", best2, 3);
                        ft->BeginObject("chosenCostTerms[sum = chosenCost]");
                        ft->Num("pointDistance", parts.points, 2); ft->Int("pointsUsed", parts.pointsUsed); ft->Num("boneSamples", parts.freeAndFar, 2);
                        ft->Floats("sampleCost[midUpper,elbow,fore1,fore2,fore3,fore4(tip),past elbow]", parts.sampleCost, 7, 2);
                        float visFloats[7]; for (int k = 0; k < 7; ++k) visFloats[k] = static_cast<float>(parts.sampleVis[k]);
                        ft->Floats("sampleVisibility[0 unknown,1 surface,2 occluded,3 FREE,4 outside]", visFloats, 7, 0);
                        ft->Num("priorToPrediction", parts.prior, 2); ft->Num("priorWeight", parts.priorWeight, 3); ft->Num("angleToPredictedUpperDeg", parts.angleToPredictedUpperDeg, 1); ft->Num("angleToPredictedLowerDeg", parts.angleToPredictedLowerDeg, 1);
                        ft->Num("restPose", parts.rest, 2); ft->Num("bendLimit", parts.bend, 2); ft->Num("bendDeg", parts.bendDeg, 1); ft->Num("kneeForward", parts.kneeForward, 2); ft->Num("kneeHinge", parts.hinge, 2);
                        ft->Num("tipBelowFloor", parts.tipHeight, 2); ft->Num("avoidLegs", parts.legAvoid, 2); ft->Num("avoidTorso", parts.torsoAvoid, 2); ft->Num("total", parts.total, 2);
                        ft->EndObject();
                        ft->EndObject();
                    }
#endif
                };
                const bool fastPath = fastAllowed && runs[0].track->healthy && runs[1].track->healthy && runs[2].track->healthy &&
                                      runs[3].track->healthy && st.framesSinceFullFit < 12 && !bodyTurning;
                TRACE(traceJson->BeginObject("fitMode"); traceJson->Bool("fastPath", fastPath); traceJson->Int("framesSinceFullFit", st.framesSinceFullFit); traceJson->Bool("bodyTurning", bodyTurning);
                      traceJson->Bool("track0healthy", runs[0].track->healthy); traceJson->Bool("track1healthy", runs[1].track->healthy); traceJson->Bool("track2healthy", runs[2].track->healthy); traceJson->Bool("track3healthy", runs[3].track->healthy); traceJson->EndObject());
                if (fastPath) {
                    ++st.framesSinceFullFit;
                    assign(1);
                    gatherPoints();
                    TRACE(traceAssign("assign1fast", 1));
                    if (cfg.recoverGrowReach > 0.0f) recover(true);
                    for (LimbRun& run : runs) fitLimb(run, 1, true);
                } else {
                    st.framesSinceFullFit = 0;
                    assign(0);
                    gatherPoints();
                    TRACE(traceAssign("assign0", 0));
                    for (LimbRun& run : runs) fitLimb(run, 0, false);
                    assign(1);
                    gatherPoints();
                    TRACE(traceAssign("assign1", 1));
                    if (cfg.recoverRadiusMm > 0.0f && level < 2) recover(false);
                    for (LimbRun& run : runs) fitLimb(run, 1, false);
                }
                assign(2);
                gatherPoints();
                TRACE(traceAssign("assign2final", 2));

                if (cfg.plausibilityGate && cloud.size() >= static_cast<size_t>(cfg.plausibleMinPoints)) {
                    size_t strictPoints = 0;
                    for (const CloudPoint& c : cloud) if (c.cls != kNone && c.bestCost < 3.0f) ++strictPoints;
                    const float share = static_cast<float>(strictPoints) / static_cast<float>(cloud.size());
                    st.fitShare = st.fitShare < 0.0f ? share : st.fitShare * 0.85f + share * 0.15f;
                    if (!st.plausible) {
                        st.plausibleGoodRun = st.fitShare >= cfg.plausibleEnterShare ? st.plausibleGoodRun + 1 : 0;
                        st.plausibleBadRun = st.fitShare < cfg.plausibleRejectShare ? st.plausibleBadRun + 1 : 0;
                        if (st.plausibleGoodRun >= cfg.plausibleEnterFrames) { st.plausible = true; st.rejected = false; st.plausibleBadRun = 0; }
                        else if (st.plausibleBadRun >= cfg.plausibleRejectFrames) st.rejected = true;
                    } else {
                        st.plausibleBadRun = st.fitShare < cfg.plausibleLeaveShare ? st.plausibleBadRun + 1 : 0;
                        if (st.plausibleBadRun >= cfg.plausibleLeaveFrames) { st.plausible = false; st.rejected = true; st.plausibleGoodRun = 0; }
                    }
                }
                const float mmPerPixelFactor = static_cast<float>(stride) / cam.fx;
                float cloudDepth = 0.0f;
                for (const CloudPoint& point : cloud) cloudDepth += point.pos.z;
                cloudDepth = cloud.empty() ? 2500.0f : cloudDepth / static_cast<float>(cloud.size());
                const float footprint = std::max(1.0f, (cloudDepth * mmPerPixelFactor) * (cloudDepth * mmPerPixelFactor));

                bool colourHelped = false;
                if (cfg.learnArmLength) {
                    for (LimbRun& run : runs) {
                        if (!run.arm || run.points.size() < 60) continue;
                        if (Angle(run.d1, run.d2) * (180.0f / 3.14159265f) > cfg.armLearnMaxBendDegrees) continue;
                        std::vector<float> distances;
                        const size_t stride = std::max<size_t>(1, run.points.size() / 150);
                        for (size_t k = 0; k < run.points.size(); k += stride) distances.push_back(Len(Sub(cloud[static_cast<size_t>(run.points[k])].pos, run.root)));
                        std::sort(distances.begin(), distances.end());
                        const float far = distances[static_cast<size_t>(static_cast<float>(distances.size() - 1) * 0.97f)];
                        st.armReach.push_back(far / ((cfg.upperArm + cfg.foreArm + cfg.handTip) * H));
                        if (st.armReach.size() > 600) st.armReach.erase(st.armReach.begin(), st.armReach.begin() + 100);
                    }
                }
                for (LimbRun& run : runs) {
                    const LimbSpec& spec = run.spec;
                    const Vec3 elbow = Add(run.root, Mul(run.d1, spec.L1));
                    const Vec3 tip = Add(elbow, Mul(run.d2, spec.L2 + spec.tipExtra));
                    const float lengths[2] = { spec.L1, spec.L2 + spec.tipExtra };
                    const float radii[2] = { spec.r1, spec.r2 };
                    float residualSum[2] = { 0, 0 };
                    int ambiguous = 0;
                    bool bins[2][8] = {};
                    double agreeSum = 0.0;
                    int agreeCount = 0;
                    for (const int index : run.points) {
                        const CloudPoint& point = cloud[static_cast<size_t>(index)];
                        float t1 = 0.0f, t2 = 0.0f;
                        const float r1 = std::fabs(SegDist(point.pos, run.root, elbow, &t1) - radii[0]);
                        const float r2 = std::fabs(SegDist(point.pos, elbow, tip, &t2) - radii[1]);
                        const int bone = r1 <= r2 ? 0 : 1;
                        const float t = bone == 0 ? t1 : t2;
                        ++run.count[bone];
                        if (point.secondCls != kNone && point.secondCls != run.cls && point.secondCost - point.bestCost < 1.2f &&
                            point.secondCls != kTorsoClass) ++ambiguous;
                        residualSum[bone] += bone == 0 ? r1 : r2;
                        bins[bone][std::min(7, static_cast<int>(t * 8.0f))] = true;
                        if (point.hasColour && colourUsable) {
                            const int k = run.arm ? 1 : 2;
                            if (st.colourValid[k] && colourWeight[k] > 0.05f) {
                                const float dr = point.rgb[0] - st.colour[k][0], dg = point.rgb[1] - st.colour[k][1], db = point.rgb[2] - st.colour[k][2];
                                agreeSum += 1.0 - std::clamp(std::sqrt(dr * dr + dg * dg + db * db) / 0.25f, 0.0f, 1.0f);
                                ++agreeCount;
                            }
                        }
                    }
                    const float ambiguity = run.points.empty() ? 0.0f : static_cast<float>(ambiguous) / static_cast<float>(run.points.size());
                    if (agreeCount >= 10) { run.colourAgree = static_cast<float>(agreeSum / agreeCount); colourHelped = true; }

                    for (int bone = 0; bone < 2; ++bone) {
                        const float expected = std::max(4.0f, lengths[bone] * 2.0f * radii[bone] * 0.8f / footprint);
                        int filled = 0;
                        for (const bool b : bins[bone]) filled += b ? 1 : 0;
                        run.fraction[bone] = static_cast<float>(run.count[bone]) / expected;
                        run.coverage[bone] = filled / 8.0f;
                        run.residual[bone] = run.count[bone] > 0 ? residualSum[bone] / run.count[bone] : 0.0f;
                        run.observed[bone] = run.count[bone] >= 5 && run.fraction[bone] >= cfg.observedFraction && run.coverage[bone] >= cfg.observedCoverage;

                        if (run.observed[bone]) {
                            run.vis[bone] = Vis::Surface;
                            run.source[bone] = Source::Measured;
                            float q = 0.30f + 0.70f * std::min(1.0f, run.fraction[bone] / 0.6f);
                            q *= 1.0f - 0.35f * std::clamp(run.residual[bone] / 45.0f, 0.0f, 1.0f);
                            q *= 0.75f + 0.25f * run.coverage[bone];
                            if (run.colourAgree >= 0.0f) q *= 0.85f + 0.15f * run.colourAgree;
                            q *= 1.0f - 0.7f * std::min(1.0f, ambiguity * 1.5f);
                            run.quality[bone] = std::clamp(q, 0.05f, 1.0f);
                        } else {
                            const Vec3 from = bone == 0 ? run.root : elbow;
                            const Vec3 to = bone == 0 ? elbow : tip;
                            int occluded = 0, freeSpace = 0, outside = 0, total = 0;
                            for (const float t : { 0.4f, 0.75f, 1.0f }) {
                                const Vis vis = Visibility(frame, cam, Lerp(from, to, t), radii[bone]);
                                ++total;
                                if (vis == Vis::Occluded) ++occluded;
                                else if (vis == Vis::Free) ++freeSpace;
                                else if (vis == Vis::Outside) ++outside;
                            }
                            if (freeSpace * 2 > total) { run.vis[bone] = Vis::Free; run.source[bone] = Source::Contradicted; }
                            else if (occluded > 0) { run.vis[bone] = Vis::Occluded; run.source[bone] = Source::Occluded; }
                            else { run.vis[bone] = outside * 2 > total ? Vis::Outside : Vis::Unknown; run.source[bone] = Source::Unseen; }
                            run.quality[bone] = 0.0f;
                        }
                    }
#ifdef ONLYKINECT_TRACE
                    if (traceJson) {
                        static const char* sourceNames[] = { "None", "Measured", "Occluded", "Contradicted", "Unseen", "Predicted", "Body" };
                        static const char* visNames[] = { "Unknown", "Surface", "Occluded", "Free", "Outside" };
                        TraceJson& t = run.trace;
                        t.BeginArray("observation[upper bone, lower bone+hand]");
                        for (int bone = 0; bone < 2; ++bone) {
                            t.BeginObject(); t.Int("points", run.count[bone]); t.Num("shareOfExpected", run.fraction[bone], 3); t.Num("coverage", run.coverage[bone], 3); t.Num("meanResidualMm", run.residual[bone], 1);
                            t.Bool("observed", run.observed[bone]); t.Str("source", sourceNames[std::min(6, static_cast<int>(run.source[bone]))]); t.Str("visibility", visNames[std::min(4, static_cast<int>(run.vis[bone]))]);
                            t.Num("quality", run.quality[bone], 3); t.EndObject();
                        }
                        t.EndArray();
                        t.Num("ambiguousPointShare", ambiguity, 3); t.Num("colourAgree", run.colourAgree, 3); t.Num("finalFitCost", run.fitCost, 1);
                    }
#endif
                }
                for (LimbRun& run : runs) {
                    const int side = run.side;
                    Vec3 d1 = run.d1, d2 = run.d2;
#ifdef ONLYKINECT_TRACE
                    const Vec3 traceFit1 = d1, traceFit2 = d2;
                    Vec3 traceAfterRepair1 = d1, traceAfterRepair2 = d2, traceAfterSwing1 = d1;
#endif
                    if (run.arm && cfg.repairContradictedArms) {
                        if (run.source[0] == Source::Contradicted) {
                            PersonState::BodyDirection body = ToBody(d1, outward[side], basis);
                            Relax(body, cfg.repairRelax);
                            d1 = FromBody(body, outward[side], basis);
                        }
                        if (run.source[1] == Source::Contradicted) d2 = d1;
                    }
                    TRACE(traceAfterRepair1 = d1; traceAfterRepair2 = d2);
                    if (run.arm) {
                        d1 = ClampSwing(d1, outward[side], basis, JT::ShoulderLeft, reliableFacing, 15.0f);
                        d2 = LimitAngle(d1, d2, Humanoid::JointConstraintFor(JT::ElbowLeft).flexExt.maxDegrees);
                    } else {
                        d1 = ClampSwing(d1, outward[side], basis, JT::HipLeft, reliableFacing, 10.0f);
                        const Humanoid::JointConstraint& kneeLimits = Humanoid::JointConstraintFor(JT::KneeLeft);
                        d2 = LimitAngle(d1, d2, kneeLimits.flexExt.maxDegrees);
                        if (reliableFacing) {
                            const float bend = std::acos(std::clamp(Dot(d1, d2), -1.0f, 1.0f)) * kDeg;
                            const bool backwards = Dot(Sub(d2, d1), basis.facing) <= 0.0f;
                            if (!backwards && bend > -kneeLimits.flexExt.minDegrees) d2 = LimitAngle(d1, d2, -kneeLimits.flexExt.minDegrees);
                        }
                    }
                    run.d1 = d1;
                    run.d2 = d2;
#ifdef ONLYKINECT_TRACE
                    if (traceJson) {
                        auto deg = [](const Vec3& a, const Vec3& b) { return std::acos(std::clamp(Dot(a, b), -1.0f, 1.0f)) * kDeg; };
                        TraceJson& t = run.trace;
                        t.BeginObject("limits"); t.Num("repairMovedUpperDeg", deg(traceFit1, traceAfterRepair1), 2); t.Num("repairMovedLowerDeg", deg(traceFit2, traceAfterRepair2), 2);
                        t.Num("swingClampMovedUpperDeg", deg(traceAfterRepair1, d1), 2); t.Num("jointLimitMovedLowerDeg", deg(traceAfterRepair2, d2), 2);
                        t.Num("totalMovedUpperDeg", deg(traceFit1, d1), 2); t.Num("totalMovedLowerDeg", deg(traceFit2, d2), 2);
                        t.Num("finalBendDeg", deg(d1, d2), 1); t.Vec("upperDir", d1, 3); t.Vec("lowerDir", d2, 3);
                        t.Vec("elbowOrKnee", Add(run.root, Mul(d1, run.spec.L1)), 0); t.Vec("tip", Add(Add(run.root, Mul(d1, run.spec.L1)), Mul(d2, run.spec.L2 + run.spec.tipExtra)), 0);
                        t.EndObject();
                    }
#endif

                    PersonState::LimbMemory& memory = *run.memory;
                    PersonState::LimbTrack& track = *run.track;
                    const PersonState::BodyDirection fitted[2] = { ToBody(d1, outward[side], basis), ToBody(d2, outward[side], basis) };
                    PersonState::BodyDirection* remembered[2] = { &memory.upper, &memory.lower };
                    for (int bone = 0; bone < 2; ++bone) {
                        PersonState::BodyDirection& m = *remembered[bone];
                        PersonState::Rate& rate = track.rate[bone];
                        if (run.observed[bone]) {
                            const float k = 0.5f;
                            rate.outward = Lerp(rate.outward, (fitted[bone].outward - m.outward) / dt, k);
                            rate.facing = Lerp(rate.facing, (fitted[bone].facing - m.facing) / dt, k);
                            rate.down = Lerp(rate.down, (fitted[bone].down - m.down) / dt, k);
                            const float speed = std::sqrt(rate.outward * rate.outward + rate.facing * rate.facing + rate.down * rate.down);
                            if (speed > 12.0f) { rate.outward *= 12.0f / speed; rate.facing *= 12.0f / speed; rate.down *= 12.0f / speed; }
                            m = fitted[bone];
                            track.lastObserved[bone] = timeSeconds;
                        } else if (run.source[bone] == Source::Contradicted) {
                            Relax(m, restRelax * 2.0f);
                            rate = PersonState::Rate();
                        } else {
                            m = fitted[bone];
                            const float damp = std::exp(-dt / 0.15f);
                            rate.outward *= damp; rate.facing *= damp; rate.down *= damp;
                        }
                        track.source[bone] = run.source[bone];
                    }
                    {
                        float weighted = 0.0f; int counted = 0;
                        for (int bone = 0; bone < 2; ++bone) if (run.observed[bone]) { weighted += run.residual[bone]; ++counted; }
                        const bool contradicted = run.source[0] == Source::Contradicted || run.source[1] == Source::Contradicted;
                        const bool hiddenOk = run.source[0] == Source::Occluded || run.source[1] == Source::Occluded;
                        track.healthy = !contradicted && ((counted > 0 && weighted / static_cast<float>(counted) < 28.0f) || (counted == 0 && hiddenOk));
                        if (cfg.fitUnhealthyCost > 0.0f && !run.points.empty() && run.fitCost / static_cast<float>(run.points.size()) > cfg.fitUnhealthyCost) track.healthy = false;
                        if (run.arm && cfg.armLastGoodStart && !run.points.empty()) {
                            const float perPoint = run.fitCost / static_cast<float>(run.points.size());
                            if (perPoint < cfg.armGoodCostPerPoint && counted > 0) { track.goodUpper = run.memory->upper; track.goodLower = run.memory->lower; track.goodTime = timeSeconds; }
                            else if (perPoint > cfg.armBadCostPerPoint) track.healthy = false;
                        }
                        bool traceHandInTorso = false;
                        if (run.arm) {
                            const Vec3 handTip = Add(Add(run.root, Mul(run.d1, run.spec.L1)), Mul(run.d2, run.spec.L2 + run.spec.tipExtra));
                            const float handHeight = Dot(sp.up, handTip) + groundOffset;
                            if (handHeight > 0.45f * H && handHeight < 0.95f * H && torsoModel.Residual(handTip) < 110.0f) { track.healthy = false; traceHandInTorso = true; }
                        }
                        TRACE(run.trace.BeginObject("health[decides next frame's fast path]"); run.trace.Bool("healthy", track.healthy); run.trace.Bool("contradicted", contradicted); run.trace.Bool("hiddenOk", hiddenOk);
                              run.trace.Int("observedBones", counted); run.trace.Num("meanResidualObservedMm", counted ? weighted / static_cast<float>(counted) : 0.0f, 1); run.trace.Bool("handTipAgainstTorso", traceHandInTorso); run.trace.EndObject());
                    }
                }
                for (const LimbRun& run : runs) {
                    const int side = run.side;
                    const LimbSpec& spec = run.spec;
                    const Vec3 elbow = Add(run.root, Mul(run.d1, spec.L1));
                    const Vec3 wrist = Add(elbow, Mul(run.d2, spec.L2));

                    auto describe = [&](Source source, bool& supported, float& hold, float& decay) {
                        supported = source == Source::Measured;
                        switch (source) {
                            case Source::Occluded: hold = cfg.occludedHoldSeconds; decay = 0.25f; break;
                            case Source::Contradicted: hold = 0.4f; decay = 2.5f; break;
                            default: hold = cfg.inferredSeconds * 1.5f; decay = 1.0f; break;
                        }
                    };
                    auto put = [&](JT joint, const Vec3& position, int bone, float q, Source source, float scale) {
                        bool supported;
                        float hold, decay;
                        describe(source, supported, hold, decay);
                        set(joint, position, supported, std::clamp(q * scale, 0.0f, 1.0f));
                        const size_t j = Index(joint);
                        sourceNow[j] = source;
                        supportCount[j] = run.count[bone];
                        supportFraction[j] = run.fraction[bone];
                        residualNow[j] = run.residual[bone];
                        agreementNow[j] = run.colourAgree;
                        holdSeconds[j] = hold;
                        decayRate[j] = decay;
                    };

                    if (run.arm) {
                        float handReach = cfg.handTip * H;
                        if (run.observed[1]) {
                            std::vector<float> along;
                            for (const int index : run.points) {
                                const Vec3& p = cloud[static_cast<size_t>(index)].pos;
                                if (SegDist(p, elbow, Add(elbow, Mul(run.d2, spec.L2 + spec.tipExtra))) > spec.r2 + 45.0f) continue;
                                along.push_back(Dot(Sub(p, wrist), run.d2));
                            }
                            if (along.size() >= 6) {
                                std::sort(along.begin(), along.end());
                                const float far = along[static_cast<size_t>(along.size() * 0.97f)];
                                handReach = std::clamp(far + 0.5f * spec.r2, 0.35f * cfg.handTip * H, cfg.handTip * H);
                            }
                        }
                        const float handCentre = std::min(cfg.handPalm * H, 0.5f * handReach);
                        TRACE(const_cast<LimbRun&>(run).trace.BeginObject("handGeometry[hand joint = wrist + lowerDir * handCentre, hand tip = wrist + lowerDir * handReach]"); const_cast<LimbRun&>(run).trace.Num("handReachMm", handReach, 1);
                              const_cast<LimbRun&>(run).trace.Num("handCentreMm", handCentre, 1); const_cast<LimbRun&>(run).trace.Num("maxReachMm", cfg.handTip * H, 1); const_cast<LimbRun&>(run).trace.Bool("reachFromPoints", run.observed[1]);
                              const_cast<LimbRun&>(run).trace.Vec("wrist", wrist, 0); const_cast<LimbRun&>(run).trace.Vec("elbow", elbow, 0); const_cast<LimbRun&>(run).trace.EndObject());
                        const bool upperSeen = run.observed[0], lowerSeen = run.observed[1];
                        const bool elbowSeen = upperSeen || lowerSeen;
                        const float elbowQuality = std::max(run.quality[0], 0.8f * run.quality[1]);
                        const int elbowBone = upperSeen ? 0 : 1;
                        put(kElbow[side], elbow, elbowBone, elbowQuality, elbowSeen ? Source::Measured : run.source[0], 1.0f);
                        put(kWrist[side], wrist, 1, run.quality[1], run.source[1], 1.0f);
                        put(kHand[side], Add(wrist, Mul(run.d2, handCentre)), 1, run.quality[1], run.source[1], 0.95f);
                        put(kHandTip[side], Add(wrist, Mul(run.d2, handReach)), 1, run.quality[1], run.source[1], 0.85f);
                    } else {
                        Vec3 ankle = wrist;
                        const float minimumAnkle = cfg.ankleMinimumHeight * H;
                        if (Dot(sp.up, ankle) + groundOffset < minimumAnkle) ankle = Add(ankle, Mul(sp.up, minimumAnkle - (Dot(sp.up, ankle) + groundOffset)));
                        const Vec3 foot = Sub(Add(ankle, Mul(basis.facing, cfg.footAhead * H)), Mul(sp.up, cfg.footBelow * H));
                        const bool upperSeen = run.observed[0], lowerSeen = run.observed[1];
                        const bool kneeSeen = upperSeen || lowerSeen;
                        const float kneeQuality = std::max(run.quality[0], 0.8f * run.quality[1]);
                        put(kKnee[side], elbow, upperSeen ? 0 : 1, kneeQuality, kneeSeen ? Source::Measured : run.source[0], 1.0f);
                        put(kAnkle[side], ankle, 1, run.quality[1], run.source[1], 1.0f);
                        put(kFoot[side], foot, 1, run.quality[1], run.source[1], 0.85f);
                    }
                }
                if (colourUsable) {
                    std::vector<int> groups[3];
                    for (size_t i = 0; i < cloud.size(); ++i) {
                        const CloudPoint& point = cloud[i];
                        if (point.cls == kNone || point.cls == kHeadClass || point.secondCost - point.bestCost < 2.5f || point.bestCost > 3.0f) continue;
                        groups[point.cls == kTorsoClass ? 0 : (point.cls <= ArmClass(1) ? 1 : 2)].push_back(static_cast<int>(i));
                    }
                    for (int k = 0; k < 3; ++k) {
                        float mean[3];
                        if (!st.colourValid[k] || !MeanColour(cloud, groups[k], mean)) continue;
                        for (int c = 0; c < 3; ++c) st.colour[k][c] = Lerp(st.colour[k][c], mean[c], 0.06f);
                    }
                }
                {
                    const size_t pixelCount = static_cast<size_t>(frame.width) * frame.height;
                    if (st.prevClass.size() != pixelCount) {
                        st.prevClass.assign(pixelCount, 0);
                        st.prevZ.assign(pixelCount, 0);
                        st.prevWritten.clear();
                    }
                    for (const int pixel : st.prevWritten) st.prevClass[static_cast<size_t>(pixel)] = 0;
                    st.prevWritten.clear();
                    for (const CloudPoint& point : cloud) {
                        if (point.cls == kNone || point.cls == kHeadClass) continue;
                        for (int y = point.py; y < std::min(point.py + stride, frame.height); ++y) {
                            for (int x = point.px; x < std::min(point.px + stride, frame.width); ++x) {
                                const int pixel = y * frame.width + x;
                                st.prevClass[static_cast<size_t>(pixel)] = static_cast<uint8_t>(point.cls + 1);
                                st.prevZ[static_cast<size_t>(pixel)] = static_cast<uint16_t>(std::min(65000.0f, point.pos.z));
                                st.prevWritten.push_back(pixel);
                            }
                        }
                    }
                }
                st.colourHelped = colourHelped;
                TRACE(traceJson->BeginArray("joints[joint index = Humanoid::JointType; filter input, internals and output of every estimated joint]"));
                for (int j = 0; j < JointCount; ++j) {
                    const JT joint = static_cast<JT>(j);
                    if (!IsEstimated(joint)) continue;
                    JointInput input;
                    input.have = have[static_cast<size_t>(j)];
                    input.position = raw[static_cast<size_t>(j)];
                    input.supported = supportedNow[static_cast<size_t>(j)];
                    input.quality = quality[static_cast<size_t>(j)];
                    input.source = sourceNow[static_cast<size_t>(j)];
                    input.supportPoints = supportCount[static_cast<size_t>(j)];
                    input.supportFraction = supportFraction[static_cast<size_t>(j)];
                    input.residualMm = residualNow[static_cast<size_t>(j)];
                    input.colourAgreement = agreementNow[static_cast<size_t>(j)];
                    input.holdSeconds = holdSeconds[static_cast<size_t>(j)];
                    input.decayPerSecond = decayRate[static_cast<size_t>(j)];
                    input.root = j == static_cast<int>(JT::SpineBase) || j == static_cast<int>(JT::SpineMid) || j == static_cast<int>(JT::SpineShoulder) ||
                                 j == static_cast<int>(JT::Neck) || j == static_cast<int>(JT::ShoulderLeft) || j == static_cast<int>(JT::ShoulderRight) ||
                                 j == static_cast<int>(JT::HipLeft) || j == static_cast<int>(JT::HipRight);
                    FilterJoint(cfg, st.filters[static_cast<size_t>(j)], input, timeSeconds, dt, frame.isKinectV2 ? 1.0f : 1.5f, traceJson, j);
                }
                TRACE(traceJson->EndArray(); traceJson->BeginArray("boneLengthProjection[after filtering each child joint is placed at parent + direction(filtered child - filtered parent) * fixed length]"));
                float rawWeightTrace = 0.0f;
                auto keepLength = [&](JT parent, JT child, float length) {
                    PersonState::Filter& p = st.filters[Index(parent)];
                    PersonState::Filter& c = st.filters[Index(child)];
                    if (!p.initialised || !c.initialised) return;
                    const Vec3 beforeProjection = c.position;
                    Vec3 direction = Norm(Sub(c.position, p.position), basis.down);
                    float rawWeight = 0.0f;
                    if (cfg.projectionFollowsRaw && have[Index(child)] && length > 1.0f) {
                        const float mismatch = std::fabs(Len(Sub(c.position, p.position)) - length) / length;
                        rawWeight = std::clamp((mismatch - 0.12f) / 0.25f, 0.0f, 1.0f);
                        if (rawWeight > 0.0f) direction = Norm(Lerp(direction, Norm(Sub(raw[Index(child)], p.position), direction), rawWeight), direction);
                    }
                    if (cfg.boneDirectionFilter && length > 1.0f) {
                        const float mismatch = std::fabs(Len(Sub(c.position, p.position)) - length) / length;
                        Vec3 target = direction;
                        if (mismatch > cfg.boneDirAgreeShare && have[Index(child)] && have[Index(parent)]) target = Norm(Sub(raw[Index(child)], raw[Index(parent)]), direction);
                        Vec3& state = st.boneDir[Index(child)];
                        bool& valid = st.boneDirValid[Index(child)];
                        if (!valid) { state = target; valid = true; }
                        else {
                            const float cosine = std::clamp(Dot(state, target), -1.0f, 1.0f);
                            const float angle = std::acos(cosine);
                            const float limit = cfg.boneDirMaxDegPerSecond * kRad * dt;
                            if (angle <= limit || cosine < -0.98f) state = target;
                            else state = Norm(Lerp(state, target, limit / angle), target);
                        }
                        direction = state;
                    }
                    c.position = Add(p.position, Mul(direction, length));
                    TRACE_LOCAL(rawWeightTrace = rawWeight);
                    TRACE(traceJson->BeginObject(); traceJson->Int("parent", static_cast<int>(parent)); traceJson->Int("child", static_cast<int>(child)); traceJson->Num("targetLengthMm", length, 1);
                          traceJson->Num("filteredLengthMm", Len(Sub(beforeProjection, p.position)), 1); traceJson->Num("directionFollowsFittedJoint", rawWeightTrace, 2); traceJson->Vec("childBefore", beforeProjection); traceJson->Vec("childAfter", c.position);
                          traceJson->Num("movedMm", Len(Sub(c.position, beforeProjection)), 1); traceJson->EndObject());
                };
                for (int side = 0; side < 2; ++side) {
                    keepLength(kShoulder[side], kElbow[side], cfg.upperArm * armScale * H);
                    keepLength(kElbow[side], kWrist[side], cfg.foreArm * armScale * H);
                    if (cfg.handAlongForearm) {
                        PersonState::Filter& w = st.filters[Index(kWrist[side])];
                        PersonState::Filter& e = st.filters[Index(kElbow[side])];
                        PersonState::Filter& h = st.filters[Index(kHand[side])];
                        PersonState::Filter& t = st.filters[Index(kHandTip[side])];
                        if (w.initialised && e.initialised) {
                            const Vec3 forearm = Norm(Sub(w.position, e.position), basis.down);
                            const Vec3 handBefore = h.position;
                            if (h.initialised) h.position = Add(w.position, Mul(forearm, cfg.handPalm * armScale * H));
                            if (t.initialised) {
                                const float full = cfg.handTip * armScale * H;
                                const float reach = std::clamp(Len(Sub(t.position, w.position)), 0.6f * full, full);
                                t.position = Add(w.position, Mul(forearm, reach));
                            }
                            TRACE(traceJson->BeginObject(); traceJson->Int("parent", static_cast<int>(kWrist[side])); traceJson->Int("child", static_cast<int>(kHand[side])); traceJson->Str("rule", "hand = wrist + forearm direction * palm length");
                                  traceJson->Vec("childBefore", handBefore); traceJson->Vec("childAfter", h.position); traceJson->Num("movedMm", Len(Sub(h.position, handBefore)), 1); traceJson->EndObject());
                        }
                    } else {
                        keepLength(kWrist[side], kHand[side], cfg.handPalm * armScale * H);
                    }
                    keepLength(kHip[side], kKnee[side], cfg.thigh * H);
                    keepLength(kKnee[side], kAnkle[side], cfg.shin * H);
                }
                TRACE(traceJson->EndArray());
            }
            if (cfg.facingVoteByWalking && !st.facingLocked && st.filters[Index(JT::SpineBase)].initialised && st.frames > 5) {
                const Vec3& v = st.filters[Index(JT::SpineBase)].velocity;
                const float away = Dot(v, sp.forward);
                const float sideways = Dot(v, sp.right);
                if (std::fabs(away) > 400.0f && std::fabs(away) > 1.5f * std::fabs(sideways)) {
                    if (away > 0.0f) ++st.awayVotes; else ++st.towardVotes;
                } else {
                    st.awayVotes = std::max(0, st.awayVotes - 1);
                    st.towardVotes = std::max(0, st.towardVotes - 1);
                }
                TRACE(traceJson->BeginObject("facingVote[facing is not locked yet: sustained movement along the camera axis decides toward / away]"); traceJson->Num("spineBaseSpeedAlongCameraMmS", away, 0); traceJson->Num("spineBaseSpeedSidewaysMmS", sideways, 0);
                      traceJson->Int("awayVotes", st.awayVotes); traceJson->Int("towardVotes", st.towardVotes); traceJson->Num("yaw", st.yaw); traceJson->EndObject());
                if (st.awayVotes >= 20 || st.towardVotes >= 20) {
                    const bool wantToward = st.towardVotes >= 20;
                    TRACE(traceJson->BeginObject("facingVoteResult"); traceJson->Bool("flipYaw180", wantToward != (std::cos(st.yaw * kRad) > 0.0f)); traceJson->Bool("wantToward", wantToward); traceJson->EndObject());
                    if (wantToward != (std::cos(st.yaw * kRad) > 0.0f)) {
                        st.yaw += 180.0f;
                        st.mappingToward = wantToward;
                        if (cfg.swapStateOnFlip > 0) SwapSides(st, cfg.swapStateOnFlip == 1);
                        st.arms.optionToward = st.legs.optionToward = wantToward;
                        st.turns.push_back({ timeSeconds, 180.0f, true });
                    }
                    st.facingLocked = true;
                }
            }
            {
                auto limitLength = [&](JT parent, JT child, float length) {
                    const PersonState::Filter& p = st.filters[Index(parent)];
                    PersonState::Filter& c = st.filters[Index(child)];
                    if (!p.initialised || !c.initialised || length <= 1.0f) return;
                    const Vec3 delta = Sub(c.position, p.position);
                    const float current = Len(delta);
                    if (current >= 0.75f * length && current <= 1.25f * length) return;
                    c.position = Add(p.position, Mul(Norm(delta, basis.down), length));
                    c.velocity = p.velocity;
                    c.acceleration = Make(0, 0, 0);
                };
                for (int side = 0; side < 2; ++side) {
                    limitLength(kShoulder[side], kElbow[side], cfg.upperArm * st.armScale * H);
                    limitLength(kElbow[side], kWrist[side], cfg.foreArm * st.armScale * H);
                    limitLength(kWrist[side], kHand[side], cfg.handPalm * st.armScale * H);
                    limitLength(kHip[side], kKnee[side], cfg.thigh * H);
                    limitLength(kKnee[side], kAnkle[side], cfg.shin * H);
                }
            }
            Skeleton& out = st.skeleton;
            out.id = sp.id;
            out.valid = true;
            if (cfg.plausibilityGate && !st.plausible && st.rejected) {
                for (const auto& other : states) {
                    const PersonState* o = other.second.get();
                    if (o && o != &st && o->plausible && o->fitShare >= st.fitShare + cfg.plausibleMargin) { out.valid = false; break; }
                }
            }
            out.heightMm = H;
            out.trackedJoints = 0;
            out.inferredJoints = 0;
            double confidenceSum = 0.0;
            int confidenceCount = 0;

            std::array<Vec3, JointCount> limited;
            std::array<bool, JointCount> limitedHas{};
            if (cfg.armMaxAccelerationMmPerSecond2 > 0.0f) {
                const float stepGrowth = cfg.armMaxAccelerationMmPerSecond2 * dt * dt + 15.0f;
                for (int side = 0; side < 2; ++side) {
                    const JT chain[4] = { kElbow[side], kWrist[side], kHand[side], kHandTip[side] };
                    const JT parents[4] = { kShoulder[side], kElbow[side], kWrist[side], kWrist[side] };
                    const float lengths[4] = { cfg.upperArm * st.armScale * H, cfg.foreArm * st.armScale * H, cfg.handPalm * st.armScale * H, 0.0f };
                    for (int link = 0; link < 4; ++link) {
                        const size_t k = Index(chain[link]);
                        const PersonState::Filter& f = st.filters[k];
                        if (!f.initialised) { st.lastLimitedValid[k] = false; continue; }
                        Vec3 position = f.position;
                        if (st.lastLimitedValid[k] && dt < 0.25f) {
                            const Vec3 step = Sub(position, st.lastLimited[k]);
                            const float distance = Len(step);
                            const float maxStep = st.lastLimitedStep[k] + stepGrowth;
                            if (distance > maxStep) {
                                position = Add(st.lastLimited[k], Mul(step, maxStep / distance));
                                const size_t pk = Index(parents[link]);
                                const Vec3 anchor = limitedHas[pk] ? limited[pk] : st.filters[pk].position;
                                if (lengths[link] > 1.0f && link < 3) position = Add(anchor, Mul(Norm(Sub(position, anchor), basis.down), lengths[link]));
                            }
                        }
                        limited[k] = position;
                        limitedHas[k] = true;
                        st.lastLimitedStep[k] = st.lastLimitedValid[k] ? Len(Sub(position, st.lastLimited[k])) : 0.0f;
                        st.lastLimited[k] = position;
                        st.lastLimitedValid[k] = true;
                    }
                }
            }
            for (int j = 0; j < JointCount; ++j) {
                const PersonState::Filter& f = st.filters[static_cast<size_t>(j)];
                JointData& data = out.joints[static_cast<size_t>(j)];
                if (!IsEstimated(static_cast<JT>(j)) || !f.initialised) {
                    data = JointData();
                    continue;
                }
                const Vec3 outputPosition = limitedHas[static_cast<size_t>(j)] ? limited[static_cast<size_t>(j)] : f.position;
                data.position = outputPosition;
                data.velocity = f.velocity;
                data.acceleration = f.acceleration;
                data.speed = Len(f.velocity);
                data.state = f.state;
                data.confidence = f.confidence;
                data.source = f.source;
                data.supportPoints = f.supportPoints;
                data.supportFraction = f.supportFraction;
                data.residualMm = f.residualMm;
                data.colourAgreement = f.colourAgreement;
                data.supported = f.supported;
                if (outputPosition.z > 1.0f) {
                    data.pixelX = frame.cx + outputPosition.x * frame.fx / outputPosition.z;
                    data.pixelY = frame.cy + outputPosition.y * frame.fy / outputPosition.z;
                }
                if (f.state == State::Tracked) ++out.trackedJoints;
                else if (f.state == State::Inferred) ++out.inferredJoints;
                if (f.state != State::NotTracked) { confidenceSum += f.confidence; ++confidenceCount; }

                auto& samples = st.history[static_cast<size_t>(j)];
                samples.emplace_back(timeSeconds, f.position);
                while (static_cast<int>(samples.size()) > cfg.historyLength) samples.pop_front();
            }

            out.meanConfidence = confidenceCount > 0 ? static_cast<float>(confidenceSum / confidenceCount) : 0.0f;
            out.colourUsed = st.colourHelped;
            const auto& bones = Bones();
            for (int b = 0; b < BoneCount; ++b) {
                BoneData& bone = out.bones[static_cast<size_t>(b)];
                bone.from = bones[static_cast<size_t>(b)].first;
                bone.to = bones[static_cast<size_t>(b)].second;
                const JointData& from = out.joints[Index(bone.from)];
                const JointData& to = out.joints[Index(bone.to)];
                bone.valid = from.state != State::NotTracked && to.state != State::NotTracked;
                if (!bone.valid) { st.previousBoneValid[static_cast<size_t>(b)] = false; continue; }

                const Vec3 delta = Sub(to.position, from.position);
                bone.lengthMm = Len(delta);
                bone.direction = Norm(delta, basis.down);
                bone.midpointVelocity = Mul(Add(from.velocity, to.velocity), 0.5f);
                bone.midpointAcceleration = Mul(Add(from.acceleration, to.acceleration), 0.5f);

                if (st.previousBoneValid[static_cast<size_t>(b)]) {
                    const float c = std::clamp(Dot(bone.direction, st.previousBoneDirection[static_cast<size_t>(b)]), -1.0f, 1.0f);
                    const float rate = std::acos(c) * kDeg / dt;
                    st.boneAngularSpeed[static_cast<size_t>(b)] = Lerp(st.boneAngularSpeed[static_cast<size_t>(b)], rate, 0.4f);
                }
                bone.angularSpeedDegPerSec = st.boneAngularSpeed[static_cast<size_t>(b)];
                st.previousBoneDirection[static_cast<size_t>(b)] = bone.direction;
                st.previousBoneValid[static_cast<size_t>(b)] = true;
            }
            MotionSummary& motion = out.motion;
            motion.yawDegrees = st.yaw;
            motion.yawRateDegPerSec = st.yawRate;
            motion.facing = std::fabs(cosYaw) < 0.35f ? Facing::Sideways : (cosYaw > 0.0f ? Facing::Toward : Facing::Away);
            motion.turning = st.turning;
            motion.turnDirection = st.turnDirection;
            motion.secondsSinceTurn = st.lastTurnEnd > -1e8 ? static_cast<float>(timeSeconds - st.lastTurnEnd) : 1e9f;
            motion.limbsSwappedByMemory = !st.mappingToward;
            motion.armsMirrored = !st.arms.optionToward;
            motion.legsMirrored = !st.legs.optionToward;
            motion.armsContradictFacing = st.arms.disagree;
            motion.legsContradictFacing = st.legs.disagree;
            motion.recentTurns = st.turns;
            const JointData& root = out.joints[Index(JT::SpineBase)];
            motion.bodyVelocity = root.velocity;
            const Vec3 horizontal = Sub(root.velocity, Mul(sp.up, Dot(root.velocity, sp.up)));
            motion.bodySpeed = Len(horizontal);
            motion.walking = motion.bodySpeed > cfg.walkingSpeedMm;
            if (cfg.handStates && frame.color && (!st.skin.valid || (++st.skinFrame % 8) == 0)) {
                const JointData& headJoint = out.joints[static_cast<size_t>(Index(JT::Head))];
                if (headJoint.state != State::NotTracked) {
                    const SkinModel face = EstimateSkin(frame, &segmentation->owner, static_cast<uint8_t>(sp.id + 1), headJoint.position, H);
                    if (face.valid) {
                        if (!st.skin.valid) st.skin = face;
                        else { st.skin.cb += 0.2f * (face.cb - st.skin.cb); st.skin.cr += 0.2f * (face.cr - st.skin.cr); }
                        st.skinMissed = 0;
                    } else if (++st.skinMissed > 40) {
                        st.skin.valid = false;
                    }
                }
            }
            if (frame.color) {
                const JointData& headJoint = out.joints[static_cast<size_t>(Index(JT::Head))];
                if (headJoint.state != State::NotTracked) {
                    int pixels = 0;
                    const float share = HeadSkinShare(frame, &segmentation->owner, static_cast<uint8_t>(sp.id + 1), headJoint.position, H, nullptr, pixels);
                    if (share >= 0.0f) {
                        st.faceFraction = st.faceFraction < 0.0f ? share : st.faceFraction + 0.35f * (share - st.faceFraction);
                        if (st.mappingToward && !st.turning && std::cos(st.yaw * kRad) > 0.866f) {
                            if (st.faceBaseline < 0.0f) st.faceBaseline = st.faceFraction;
                            else if (st.faceFraction >= st.faceBaseline) st.faceBaseline += 0.2f * (st.faceFraction - st.faceBaseline);
                            else st.faceBaseline -= 0.0007f * (st.faceBaseline - st.faceFraction);
                            ++st.faceBaselineFrames;
                        }
                        const bool faceLooksFront = st.faceBaselineFrames >= 30 && st.faceBaseline > 0.08f && st.faceFraction >= cfg.faceTowardRatio * st.faceBaseline;
                        if (cfg.faceCue && !st.mappingToward && faceLooksFront && timeSeconds >= st.faceLockUntil && timeSeconds >= st.correctionLockUntil) {
                            if (++st.faceSeenRun >= cfg.faceTowardFrames) {
                                st.yaw += st.yaw > 0.0f ? -180.0f : 180.0f;
                                st.yawRate = 0.0f;
                                st.awaySeconds = 0.0f;
                                st.mappingToward = true;
                                st.inTurn = false;
                                st.faceSeenRun = 0;
                                st.lastFaceFlip = timeSeconds;
                            }
                        } else {
                            st.faceSeenRun = 0;
                        }
                        const bool faceLooksBack = st.faceBaselineFrames >= 90 && st.faceBaseline > 0.08f && st.faceFraction <= cfg.faceAwayRatio * st.faceBaseline;
                        if (cfg.faceCue && cfg.faceAwayFrames > 0 && st.mappingToward && !st.turning && faceLooksBack && timeSeconds >= st.faceLockUntil && timeSeconds >= st.correctionLockUntil) {
                            if (++st.faceLostRun >= cfg.faceAwayFrames) {
                                st.yaw += st.yaw > 0.0f ? -180.0f : 180.0f;
                                st.yawRate = 0.0f;
                                st.mappingToward = false;
                                st.inTurn = false;
                                st.faceLostRun = 0;
                            }
                        } else {
                            st.faceLostRun = 0;
                        }
                    }
                }
            }
            for (int side = 0; side < 2; ++side) {
                HandData& hand = side == 0 ? out.leftHand : out.rightHand;
                HandMeasurement measurement;
                if (cfg.handStates) {
                    const JointData& wrist = out.joints[static_cast<size_t>(Index(kWrist[side]))];
                    const JointData& palm = out.joints[static_cast<size_t>(Index(kHand[side]))];
                    const JointData& tip = out.joints[static_cast<size_t>(Index(kHandTip[side]))];
                    const bool seated = sp.airborneMm < -1.0f;
                    const State needed = seated ? State::Tracked : State::Inferred;
                    const bool armSeen = (!seated || cfg.seatedHandStates) && wrist.state >= needed && palm.state >= needed && tip.state >= needed
                        && std::min(wrist.confidence, palm.confidence) >= cfg.handMinimumJointConfidence;
                    TRACE(traceJson->BeginObject(side == 0 ? "handInputLabelLeft[the hand is measured in the depth image around the OUTPUT wrist, aimed along wrist -> hand tip]" : "handInputLabelRight[the hand is measured in the depth image around the OUTPUT wrist, aimed along wrist -> hand tip]");
                          traceJson->Bool("armSeen", armSeen); traceJson->Bool("seated", seated); traceJson->Int("neededState[1 inferred, 2 tracked]", static_cast<int>(needed));
                          traceJson->Int("wristState", static_cast<int>(wrist.state)); traceJson->Int("palmState", static_cast<int>(palm.state)); traceJson->Int("tipState", static_cast<int>(tip.state));
                          traceJson->Num("wristConfidence", wrist.confidence, 3); traceJson->Num("palmConfidence", palm.confidence, 3); traceJson->Num("tipConfidence", tip.confidence, 3); traceJson->Num("minimumJointConfidence", cfg.handMinimumJointConfidence, 2);
                          traceJson->Vec("wrist", wrist.position); traceJson->Vec("palm", palm.position); traceJson->Vec("tip", tip.position); traceJson->Bool("skinModelValid", st.skin.valid);
                          traceJson->Num("skinCb", st.skin.cb, 3); traceJson->Num("skinCr", st.skin.cr, 3); traceJson->EndObject());
                    if (armSeen) {
                        const Vec3 along = Sub(tip.position, wrist.position);
                        measurement = MeasureHand(frame, &segmentation->owner, static_cast<uint8_t>(sp.id + 1), wrist.position, along,
                                                  cfg.handTip * H, cfg.handOpenLengthRatio, st.skin.valid ? &st.skin : nullptr);
                    }
                }
                if (sp.airborneMm < -1.0f) {
                    SkeletonEstimator::Settings seatedCfg = cfg;
                    seatedCfg.handEnterScore = cfg.handEnterScore * cfg.seatedHandEvidenceScale;
                    seatedCfg.handLeaveScore = cfg.handLeaveScore * cfg.seatedHandEvidenceScale;
                    StepHand(seatedCfg, hand, st.handQuality[side], st.handMissed[side], measurement, traceJson, side == 0 ? "handStateLabelLeft" : "handStateLabelRight");
                } else {
                    StepHand(cfg, hand, st.handQuality[side], st.handMissed[side], measurement, traceJson, side == 0 ? "handStateLabelLeft" : "handStateLabelRight");
                }
            }
#ifdef ONLYKINECT_TRACE
            if (traceJson) {
                traceJson->BeginArray("output[joint index, x, y, z, state 0 not tracked / 1 inferred / 2 tracked, confidence]");
                for (int j = 0; j < JointCount; ++j) {
                    if (!IsEstimated(static_cast<JT>(j))) continue;
                    const JointData& d = out.joints[static_cast<size_t>(j)];
                    const float row[6] = { static_cast<float>(j), d.position.x, d.position.y, d.position.z, static_cast<float>(static_cast<int>(d.state)), d.confidence };
                    traceJson->Floats(nullptr, row, 6, 1);
                }
                traceJson->EndArray();
                traceJson->Int("motionFacing", static_cast<int>(motion.facing)); traceJson->Num("yawDegrees", motion.yawDegrees);
            }
#endif

            st.lastTime = timeSeconds;
            skeletons.push_back(out);
        }
    }
    for (auto it = states.begin(); it != states.end();) {
        PersonState& st = *it->second;
        if (seen.count(it->first)) { ++it; continue; }

        const double hiddenFor = timeSeconds - st.lastSegmentedTime;
        if (hiddenFor > 3.0) { it = states.erase(it); continue; }

        if (hiddenFor <= cfg.hiddenPersonSeconds && st.skeleton.valid && static_cast<int>(skeletons.size()) < cfg.maximumSkeletons) {
            const float dt = std::clamp(static_cast<float>(timeSeconds - st.lastTime), 0.005f, 0.100f);
            Skeleton out = st.skeleton;
            const PersonState::Filter& rootFilter = st.filters[Index(JT::SpineBase)];
            const Vec3 bodyVelocity = rootFilter.initialised ? rootFilter.velocity : Make(0, 0, 0);
            for (int j = 0; j < JointCount; ++j) {
                PersonState::Filter& f = st.filters[static_cast<size_t>(j)];
                if (!f.initialised) continue;
                f.position = Add(f.position, Mul(bodyVelocity, dt * 0.8f));
                f.velocity = Mul(bodyVelocity, 0.85f);
                f.acceleration = Make(0, 0, 0);
                f.supported = false;
                f.state = hiddenFor <= cfg.inferredSeconds ? State::Inferred : State::NotTracked;
                f.confidence *= 0.95f;

                JointData& data = out.joints[static_cast<size_t>(j)];
                data.position = f.position;
                data.velocity = f.velocity;
                data.acceleration = f.acceleration;
                data.speed = Len(f.velocity);
                data.state = f.state;
                data.confidence = f.confidence;
                data.source = Source::Unseen;
                data.supported = false;
                if (f.position.z > 1.0f) {
                    data.pixelX = frame.cx + f.position.x * frame.fx / f.position.z;
                    data.pixelY = frame.cy + f.position.y * frame.fy / f.position.z;
                }
            }
            out.trackedJoints = 0;
            out.inferredJoints = 0;
            double hiddenConfidence = 0.0;
            int hiddenCount = 0;
            for (const JointData& data : out.joints) {
                if (data.state == State::Inferred) ++out.inferredJoints;
                if (data.state != State::NotTracked) { hiddenConfidence += data.confidence; ++hiddenCount; }
            }
            out.meanConfidence = hiddenCount > 0 ? static_cast<float>(hiddenConfidence / hiddenCount) : 0.0f;
            out.leftHand = HandData();
            out.rightHand = HandData();
            st.handMissed[0] = st.handMissed[1] = 1000;
            st.handQuality[0] = st.handQuality[1] = 0.0f;
            st.lastTime = timeSeconds;
            st.skeleton = out;
            skeletons.push_back(out);
        }
        ++it;
    }
}
const char* SkeletonEstimator::SourceName(Source source) {
    switch (source) {
        case Source::Measured: return "measured";
        case Source::Occluded: return "occluded";
        case Source::Unseen: return "unseen";
        case Source::Contradicted: return "contradicted";
        case Source::Body: return "body";
        default: return "none";
    }
}

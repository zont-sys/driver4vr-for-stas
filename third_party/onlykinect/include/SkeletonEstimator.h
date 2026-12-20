#ifndef SKELETONESTIMATOR_H
#define SKELETONESTIMATOR_H

#include "Humanoid.h"
#include "HumanoidDetector.h"

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
class TraceJson;

class SkeletonEstimator {
public:
    using JointType = Humanoid::JointType;
    using Vec3 = HumanoidDetector::Point3;

    static constexpr int JointCount = static_cast<int>(JointType::Count);
    static constexpr int BoneCount = 22;

    enum class Facing { Toward, Away, Sideways };
    enum class Source {
        None,
        Measured,
        Occluded,
        Unseen,
        Contradicted,
        Body
    };
    static const char* SourceName(Source source);

    struct JointData {
        Vec3 position;
        Vec3 velocity;
        Vec3 acceleration;
        float speed = 0.0f;
        Humanoid::TrackingState state = Humanoid::TrackingState::NotTracked;
        float confidence = 0.0f;
        Source source = Source::None;
        int supportPoints = 0;
        float supportFraction = 0.0f;
        float residualMm = 0.0f;
        float colourAgreement = -1.0f;
        bool supported = false;
        float pixelX = 0.0f;
        float pixelY = 0.0f;
    };
    struct BoneData {
        JointType from = JointType::SpineBase;
        JointType to = JointType::SpineMid;
        bool valid = false;
        float lengthMm = 0.0f;
        Vec3 direction;
        Vec3 midpointVelocity;
        Vec3 midpointAcceleration;
        float angularSpeedDegPerSec = 0.0f;
    };
    struct SkinModel {
        bool valid = false;
        float cb = 128.0f;
        float cr = 128.0f;
    };
    struct HandMeasurement {
        bool valid = false;
        bool merged = false;
        bool usedColour = false;
        float score = 0.0f;
        float quality = 0.0f;
        float lengthRatio = 0.0f;
        float solidity = 0.0f;
        float areaRatio = 0.0f;
        float fingerFraction = 0.0f;
        float skinFraction = 0.0f;
        float pixelsAcross = 0.0f;
        int pixels = 0;
        int fingerPieces = 0;
#ifdef ONLYKINECT_TRACE
        const char* reject = "not measured";
        int centreX = 0, centreY = 0, roiWidth = 0, roiHeight = 0, candidates = 0, escapePixels = 0, handPixels = 0;
        float seedDepth = 0.0f, expectedPixels = 0.0f, anchor = 0.0f, handStart = 0.0f, far = 0.0f, resolutionTrust = 0.0f;
        float sLength = 0.0f, sSolidity = 0.0f, sFingers = 0.0f, sArea = 0.0f, wLength = 0.0f, wSolidity = 0.0f, wFingers = 0.0f, wArea = 0.0f;
        float handLengthMm = 0.0f, centreDepth = 0.0f;
#endif
    };
    struct HandData {
        Humanoid::HandState state = Humanoid::HandState::Unknown;
        float confidence = 0.0f;
        float score = 0.0f;
        HandMeasurement last;
    };

    struct TurnEvent {
        double time = 0.0;
        float degrees = 0.0f;
        bool correction = false;
    };
    struct MotionSummary {
        float yawDegrees = 0.0f;
        float yawRateDegPerSec = 0.0f;
        Facing facing = Facing::Toward;
        bool turning = false;
        int turnDirection = 0;
        float secondsSinceTurn = 1e9f;
        bool limbsSwappedByMemory = false;
        bool armsMirrored = false;
        bool legsMirrored = false;
        int armsContradictFacing = 0;
        int legsContradictFacing = 0;
        Vec3 bodyVelocity;
        float bodySpeed = 0.0f;
        bool walking = false;
        std::vector<TurnEvent> recentTurns;
    };

    struct Skeleton {
        int id = -1;
        bool valid = false;
        float heightMm = 0.0f;
        float meanConfidence = 0.0f;
        bool colourUsed = false;
        int trackedJoints = 0;
        int inferredJoints = 0;
        std::array<JointData, JointCount> joints;
        std::array<BoneData, BoneCount> bones;
        MotionSummary motion;
        HandData leftHand;
        HandData rightHand;

        const JointData& Get(JointType joint) const { return joints[static_cast<size_t>(joint)]; }
    };

    struct Settings {
        float spineBaseHeight = 0.530f;
        float spineMidHeight = 0.690f;
        float spineShoulderHeight = 0.830f;
        float neckHeight = 0.870f;
        float shoulderHalfSpan = 0.120f;
        float hipHalfSpan = 0.060f;
        float upperArm = 0.186f;
        float foreArm = 0.146f;
        float handPalm = 0.054f;
        float handTip = 0.108f;
        float thigh = 0.245f;
        float shin = 0.246f;
        float footAhead = 0.085f;
        float footBelow = 0.020f;
        float ankleMinimumHeight = 0.025f;
        float headDepth = 0.048f;
        float torsoDepth = 0.057f;
        float upperArmDepth = 0.020f;
        float foreArmDepth = 0.017f;
        float thighDepth = 0.040f;
        float shinDepth = 0.028f;
        float alphaSupported = 0.60f;
        float alphaDerived = 0.30f;
        float alphaRoot = 0.45f;
        float fastGainBoost = 1.5f;
        float fastSpeedMmPerSec = 800.0f;
        float fastSpeedRangeMmPerSec = 1200.0f;
        float movingGainBoost = 0.0f;
        float outlierGateMm = 260.0f;
        int outliersBeforeAccepting = 4;
        bool handAlongForearm = false;
        bool projectionFollowsRaw = false;
        float armMaxAccelerationMmPerSecond2 = 0.0f;
        bool boneDirectionFilter = false;
        float boneDirMaxDegPerSecond = 900.0f;
        float boneDirAgreeShare = 0.20f;
        bool smoothCatchUp = true;
        int catchUpFrames = 2;
        float catchUpGain = 0.6f;
        float farConsistencyMm = 160.0f;
        float recoverGrowReach = 1.10f;
        float recoverGrowStepMm = 30.0f;
        float recoverGrowForearmShare = 0.20f;
        int armOverloadPoints = 400;
        float armOverloadTorsoResidual = 1.2f;
        float recoverGrowMinLeanCos = 0.94f;
        int recoverGrowMaxPoints = 400;
        bool plausibilityGate = true;
        float plausibleEnterShare = 0.85f;
        int plausibleEnterFrames = 30;
        float plausibleRejectShare = 0.62f;
        int plausibleRejectFrames = 20;
        float plausibleLeaveShare = 0.45f;
        int plausibleLeaveFrames = 90;
        float plausibleMargin = 0.20f;
        int plausibleMinPoints = 150;
        float armFreePenalty = 100.0f;
        float armCompetitiveMargin = 2.5f;
        float armJumpPenalty = 25.0f;
        int armJumpFadeFrames = 4;
        float armJumpFreeMm = 200.0f;
        bool armOutStarts = true;
        float armLastGoodMaxTiltCos = 0.96f;
        bool armLastGoodStart = true;
        float armGoodCostPerPoint = 0.45f;
        float armBadCostPerPoint = 0.6f;
        float armLastGoodSeconds = 4.0f;
        float fitUnhealthyCost = 0.0f;
        float armRestWeight = 0.0f;
        float torsoCoreFraction = 0.0f;
        float torsoAssignBonus = 0.0f;
        bool repairContradictedArms = false;
        float repairRelax = 0.7f;
        float legHingeWeight = 1.0f;
        float legAvoidRadius = 0.045f;
        float legAvoidWeight = 8.0f;
        bool learnArmLength = true;
        float armScaleMin = 0.95f, armScaleMax = 1.15f;
        float armReachBias = 1.03f;
        float armLearnMaxBendDegrees = 25.0f;
        float armScaleRate = 0.01f;
        float leanHeightFactor = 0.70f;
        float jumpConfidenceDrop = 0.30f;
        float jumpLowConfidence = 0.35f;
        float jumpHighConfidence = 0.50f;
        int lowConfidenceOutlierFactor = 3;
        float stillGain = 0.70f;
        float stillSpeedMm = 45.0f;
        float movingSpeedMm = 260.0f;
        float stillResidualMm = 14.0f;
        float movingResidualMm = 55.0f;
        float velocitySmoothing = 0.50f;
        float accelerationSmoothing = 0.35f;
        float restPoseSeconds = 1.5f;
        float inferredSeconds = 1.0f;
        float occludedHoldSeconds = 3.0f;
        float occludedConfidenceFloor = 0.30f;
        bool adaptiveQuality = true;
        int forceQualityLevel = -1;
        float stallClampFactor = 2.5f;
        int framesToLowerQuality = 8;
        int framesToRaiseQuality = 30;
        float timeBudgetMs = 18.0f;
        int maximumSkeletons = 4;
        int maximumFitPoints = 200;
        float assignSigmaMm = 24.0f;
        float outlierCost = 14.0f;
        float recoverRadiusMm = 32.0f;
        float observedFraction = 0.16f;
        float observedCoverage = 0.30f;
        float motionPredictionDamping = 0.8f;
        int maximumTorsoFitPoints = 120;
        float standingHeightDecayPerSecond = 0.0003f;
        float colourWeight = 1.0f;
        float colourMinimumBrightness = 40.0f;
        float colourMaximumBrightness = 235.0f;
        float hiddenPersonSeconds = 0.6f;
        bool handStates = true;
        float handOpenLengthRatio = 0.74f;
        float handEnterScore = 0.22f;
        float handLeaveScore = 0.08f;
        float handScoreSmoothing = 0.30f;
        bool seatedHandStates = false;
        float seatedHandEvidenceScale = 3.0f;
        float handMinimumJointConfidence = 0.30f;
        int handFramesToForget = 8;
        float minimumYawConfidence = 0.20f;
        float maximumYawStepDegrees = 70.0f;
        float yawGain = 0.35f;
        float awayRevertSeconds = 0.0f;
        float flipStormSeconds = 2.5f;
        float flipStormLockSeconds = 6.0f;
        float faceUndoneSeconds = 3.0f;
        bool faceCue = true;
        float faceTowardRatio = 0.93f;
        float faceAwayRatio = 0.80f;
        int faceAwayFrames = 0;
        int faceTowardFrames = 8;
        float cancelledTurnWindowSeconds = 1.5f;
        float cancelledTurnMinLineDegrees = 15.0f;
        int cancelledTurnMinRunFrames = 2;
        float yawTurningTravelScale = 1.0f;
        float yawTurningGain = 0.0f;
        float yawMomentum = 1.0f;
        float yawRateClampDegPerSec = 0.0f;
        float turningRateDegPerSec = 35.0f;
        float turnRecordedDegrees = 45.0f;
        float continuityPriorMeters = 0.22f;
        int framesToCorrectFacing = 15;
        bool facingVoteByWalking = false;
        int swapStateOnFlip = 0;
        int armsInsistFrames = 30;
        float walkingSpeedMm = 350.0f;
        int historyLength = 90;
    };

    SkeletonEstimator();
    ~SkeletonEstimator();

    Settings settings;
    void Update(const std::shared_ptr<const HumanoidDetector::BodySegmentation>& segmentation,
                const DepthFrame& frame, double timeSeconds);

    const std::vector<Skeleton>& GetSkeletons() const { return skeletons; }
    int GetQualityLevel() const { return qualityLevel; }
    float GetAverageFrameMs() const { return averageFrameMs; }

    const Skeleton* Find(int personId) const;
    std::vector<std::pair<double, Vec3>> GetJointHistory(int personId, JointType joint) const;

    void Reset();
    static HandMeasurement MeasureHand(const DepthFrame& frame, const std::vector<uint8_t>* owner, uint8_t ownerCode,
                                       const Vec3& wrist, const Vec3& direction, float handLengthMm, float openLengthRatio = 0.74f,
                                       const SkinModel* skin = nullptr);
    static SkinModel EstimateSkin(const DepthFrame& frame, const std::vector<uint8_t>* owner, uint8_t ownerCode, const Vec3& head, float heightMm);
    static bool IsEstimated(JointType joint);
    static const char* JointName(JointType joint);
    static const std::array<std::pair<JointType, JointType>, BoneCount>& Bones();

    void SetTrace(bool enabled) { traceEnabled = enabled; }
    bool TraceEnabled() const { return traceEnabled; }
    std::string TakeTrace() { std::string text; text.swap(traceText); return text; }
    static Vector3 ToSdkMeters(const Vec3& cameraMm);
    struct PersonState;

private:
    bool traceEnabled = false;
    bool traceSettingsWritten = false;
    std::string traceText;
    TraceJson* traceJson = nullptr;
    static void SwapSides(PersonState& state, bool continuity);
    std::map<int, std::shared_ptr<PersonState>> states;
    std::vector<Skeleton> skeletons;
    float averageFrameMs = 0.0f;
    float recentFrameMs[15] = {};
    int recentFrameCount = 0;
    int recentFramePos = 0;
    int qualityLevel = 0;
    int overloadFrames = 0;
    int underloadFrames = 0;
    double lastTime = 0.0;
};

#endif
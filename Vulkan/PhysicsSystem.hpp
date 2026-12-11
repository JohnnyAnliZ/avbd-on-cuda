#pragma once
#include "mat4.hpp"
#include "Transform.hpp"
#include <cstddef>
#include <vector>

struct CUevent_st;

inline constexpr int MORTON_BLOCK_SIZE = 256;

struct RigidBody {
    vec3 position;
    quat orientation;

    vec3 linearVelocity;
    vec3 angularVelocity;

    float inverseMass;
    vec3 inverseInertia;
    vec3 halfExtents;
};

struct PhysicsInput {
    int selectedBody = -1;
    vec3 impulse = vec3(0.0f, 0.0f, 0.0f);
};

struct PhysicsStepTimings {
    double broad_phase_ms = 0.0;
    double traversal_ms = 0.0;
    double contacts_and_download_ms = 0.0;
    double schedule_ms = 0.0;
    double coloring_ms = 0.0;
    double schedule_upload_ms = 0.0;
    double friction_schedule_ms = 0.0;
    double friction_solve_ms = 0.0;
    uint64_t candidate_pairs = 0;
    uint64_t active_manifolds = 0;
    uint64_t contact_points = 0;
};

struct BVHNode {
    AABB bounds;
    int left;
    int right;
    int parent;
    int rightmostLeaf; // Index in Morton leaf order, inclusive.
};

struct CollisionPair {
    uint32_t first;
    uint32_t second;
};

struct SATResult {
    bool hit;
    vec3 normal;       // Unit vector pointing from A toward B.
    float depth;       // Positive for penetration, zero for touching.
    int axisA;         // -1 if the winning axis doesn't use an axis of A.
    int axisB;         // -1 if the winning axis doesn't use an axis of B.
};

struct SATBox {
    vec3 axes[3];
    float half[3];
};

struct Contact {
    vec3 localA;
    vec3 localB;
    float lambda = 0.0f;
};

struct ContactManifold {
    static constexpr uint32_t max_points = 8;
    uint32_t count;
    vec3 normal;
    Contact contacts[max_points];
};

struct ContactBox {
    vec3 center;
    vec3 axis[3];
    float half[3];
};


struct AVBDStepPose {
    vec3 position;
    quat orientation;
};

struct AVBDStepBody {
    AVBDStepPose previous;
    AVBDStepPose predicted;
};


class PhysicsSystem {
public:
    PhysicsSystem() = default;
    ~PhysicsSystem();

    PhysicsSystem(const PhysicsSystem&) = delete;
    PhysicsSystem& operator=(const PhysicsSystem&) = delete;

    void initialize(const RigidBody* bodies, const mat4* BODY_FROM_LOCALS,
                    const mat4* BODY_FROM_LOCAL_NORMALS, size_t count,
                    bool dynamic = true, const AABB* mortonBounds = nullptr,
                    float friction = 0.0f);

    void AVBD_step(PhysicsInput input, const mat4& CLIP_FROM_WORLD,
               Transform* output, float dt = 1.0f / 60.0f,
               PhysicsStepTimings* timings = nullptr, bool count_contacts = false);

    void read_bodies(std::vector<RigidBody>& bodies) const;

private:
    RigidBody* deviceBodies = nullptr;      //buffer of RigidBody types, computed and uploaded once. Kept track of on GPU for physics calculations

    AABB* deviceAABBs = nullptr;            // n entries, indexed by body ID

    uint64_t* deviceMortonKeys = nullptr;   // n entries
    uint64_t* deviceSortedMortonKeys = nullptr;   // n entries, sorted
    uint32_t lastMortonBody = UINT32_MAX;       // Lone static collider, when present.
    size_t sortTempBytes = 0;
    uint64_t* deviceSortTemp = nullptr;     // might have different number of bytes cuz it's used for sorting

    // layout :
    //      n - 1 internal nodes followed by n leaf nodes
    BVHNode* nodes = nullptr;
    // to atomically have each inner node only be visited once in the bottom-up inner nodes bound filling 
    int *arrivals = nullptr;

    uint64_t *deviceCollisionCount_ptr = nullptr;
    uint64_t maxCollisionCount = 0;
    CollisionPair *cp_list = nullptr; 

    SATResult *deviceSATResults = nullptr;// aligned with collision pairs

    ContactManifold *deviceManifolds = nullptr;// aligned with collision pairs

    AVBDStepBody* deviceStepBodies = nullptr;
    uint8_t* deviceContactMasks = nullptr;
    uint64_t* deviceContactOffsets = nullptr;
    uint64_t* deviceIncidentPairs = nullptr;
    uint32_t* deviceColorBodies = nullptr;

    float frictionCoefficient = 0.0f;
    size_t frictionCapacity = 0;
    uint64_t* deviceFrictionPairs = nullptr;
    vec2 (*deviceFrictionImpulses)[ContactManifold::max_points] = nullptr;

    CUevent_st* profileStart = nullptr;
    CUevent_st* profileEnd = nullptr;

    //world bounds for LBVH
    bool dynamicMortonBounds = true;
    AABB *deviceMortonBounds = nullptr;
    AABB *devicePartialMortonBounds = nullptr;

    mat4* device_BODY_FROM_LOCALS = nullptr;//fixed when loaded,  used when mesh origin is not center of mass
    mat4* device_BODY_FROM_LOCAL_NORMALS = nullptr;//fixed when loaded,  used when mesh origin is not center of mass

    size_t bodyCount = 0;
};

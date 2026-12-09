#pragma once
#include "mat4.hpp"
#include "Transform.hpp"
#include <cstddef>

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


class PhysicsSystem {
public:
    PhysicsSystem() = default;
    ~PhysicsSystem();

    PhysicsSystem(const PhysicsSystem&) = delete;
    PhysicsSystem& operator=(const PhysicsSystem&) = delete;

    void initialize(const RigidBody* bodies, const mat4* BODY_FROM_LOCALS, const mat4* BODY_FROM_LOCAL_NORMALS, size_t count);

    void AVBD_step(PhysicsInput input, const mat4 &CLIP_FROM_WORLD, Transform *output);

private:
	//buffer of RigidBody types, computed and uploaded once. Kept track of on GPU for physics calculations
    RigidBody* deviceBodies = nullptr;
    AABB* deviceAABBs = nullptr;            // N entries, indexed by body ID
    uint64_t* deviceMortonKeys = nullptr;   // N entries, sorted in place if supported
    mat4* device_BODY_FROM_LOCALS = nullptr;//fixed when loaded,  used when mesh origin is not center of mass
    mat4* device_BODY_FROM_LOCAL_NORMALS = nullptr;//fixed when loaded,  used when mesh origin is not center of mass

    size_t bodyCount = 0;
};
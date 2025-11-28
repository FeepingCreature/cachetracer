/**
 * Scene graph for analytical ray tracing
 */
module scene;

import vec3;
import std.math : sqrt, floor, abs;

/**
 * Ray for intersection testing
 */
struct Ray {
    Vec3 origin;
    Vec3 direction;
    
    Vec3 at(float t) const {
        return origin + direction * t;
    }
}

/**
 * Hit information from ray-object intersection
 */
struct HitInfo {
    bool hit;
    float t;           // Distance along ray
    Vec3 point;        // Hit point in world space
    Vec3 normal;       // Surface normal at hit point
    Vec3 color;        // Surface color at hit point
    
    static HitInfo miss() {
        return HitInfo(false, float.infinity, Vec3(), Vec3(), Vec3());
    }
}

/**
 * Base class for scene objects
 */
abstract class SceneNode {
    /**
     * Ray-object intersection test
     * Returns HitInfo with hit=true if ray intersects, hit=false otherwise
     * tMin/tMax define the valid range for intersections
     */
    abstract HitInfo intersect(Ray ray, float tMin = 0.001f, float tMax = float.infinity);
}

/**
 * Infinite plane at y = height
 */
class Plane : SceneNode {
    float height;
    
    this(float height = 0.0f) {
        this.height = height;
    }
    
    override HitInfo intersect(Ray ray, float tMin = 0.001f, float tMax = float.infinity) {
        // Plane equation: y = height
        // Ray: origin + t * direction
        // Solve: origin.y + t * direction.y = height
        // t = (height - origin.y) / direction.y
        
        if (abs(ray.direction.y) < 1e-8f) {
            // Ray is parallel to plane
            return HitInfo.miss();
        }
        
        float t = (height - ray.origin.y) / ray.direction.y;
        
        if (t < tMin || t > tMax) {
            return HitInfo.miss();
        }
        
        Vec3 point = ray.at(t);
        Vec3 normal = Vec3(0, 1, 0);  // Always pointing up
        
        // Flip normal if ray hits from below
        if (ray.direction.y > 0) {
            normal = Vec3(0, -1, 0);
        }
        
        // Checkerboard pattern
        float scale = 1.0f;
        int cx = cast(int)floor(point.x / scale);
        int cz = cast(int)floor(point.z / scale);
        int pattern = (cx + cz) & 1;
        
        Vec3 color;
        if (pattern == 0) {
            color = Vec3(0.2f, 0.2f, 0.2f);  // Dark squares
        } else {
            color = Vec3(0.8f, 0.8f, 0.8f);  // Light squares
        }
        
        return HitInfo(true, t, point, normal, color);
    }
}

/**
 * Sphere centered at position with given radius
 */
class Sphere : SceneNode {
    Vec3 center;
    float radius;
    Vec3 albedo;
    
    this(Vec3 center, float radius, Vec3 albedo = Vec3(0.8f, 0.3f, 0.3f)) {
        this.center = center;
        this.radius = radius;
        this.albedo = albedo;
    }
    
    override HitInfo intersect(Ray ray, float tMin = 0.001f, float tMax = float.infinity) {
        // Sphere equation: |p - center|^2 = radius^2
        // Ray: origin + t * direction
        // Substituting: |origin + t*dir - center|^2 = radius^2
        // Let oc = origin - center
        // |oc + t*dir|^2 = radius^2
        // (oc + t*dir) · (oc + t*dir) = radius^2
        // t^2(dir·dir) + 2t(dir·oc) + (oc·oc) - radius^2 = 0
        // Quadratic: at^2 + bt + c = 0
        
        Vec3 oc = ray.origin - center;
        float a = ray.direction.dot(ray.direction);
        float halfB = oc.dot(ray.direction);
        float c = oc.dot(oc) - radius * radius;
        
        float discriminant = halfB * halfB - a * c;
        
        if (discriminant < 0) {
            return HitInfo.miss();
        }
        
        float sqrtD = sqrt(discriminant);
        
        // Find nearest root in acceptable range
        float t = (-halfB - sqrtD) / a;
        if (t < tMin || t > tMax) {
            t = (-halfB + sqrtD) / a;
            if (t < tMin || t > tMax) {
                return HitInfo.miss();
            }
        }
        
        Vec3 point = ray.at(t);
        Vec3 normal = (point - center) * (1.0f / radius);  // Normalized outward normal
        
        return HitInfo(true, t, point, normal, albedo);
    }
}

/**
 * Scene containing multiple objects
 */
class Scene {
    SceneNode[] nodes;
    
    void add(SceneNode node) {
        nodes ~= node;
    }
    
    /**
     * Trace ray through scene, find closest intersection
     */
    HitInfo trace(Ray ray, float tMin = 0.001f, float tMax = float.infinity) {
        HitInfo closest = HitInfo.miss();
        float closestT = tMax;
        
        foreach (node; nodes) {
            HitInfo hit = node.intersect(ray, tMin, closestT);
            if (hit.hit && hit.t < closestT) {
                closest = hit;
                closestT = hit.t;
            }
        }
        
        return closest;
    }
}

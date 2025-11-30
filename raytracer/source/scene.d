/**
 * Scene graph for analytical ray tracing
 */
module scene;

import vec3;
import std.algorithm : min, max;
import std.math : sqrt, floor, abs;
import std.random : uniform;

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
 * Material properties for shading
 */
struct Material {
    Vec3 diffuse = Vec3(0.8f, 0.8f, 0.8f);   // Diffuse color (Lambertian)
    Vec3 emissive = Vec3(0.0f, 0.0f, 0.0f);  // Self-illumination (for sky, lights)
    
    static Material diffuseColor(Vec3 color) {
        return Material(color, Vec3(0));
    }
    
    static Material emissiveColor(Vec3 color) {
        return Material(Vec3(0), color);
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
    Material material; // Surface material
    
    static HitInfo miss() {
        return HitInfo(false, float.infinity, Vec3(), Vec3(), Material());
    }
}

/**
 * Generate a random direction in the hemisphere around a normal
 * Uses rejection sampling for uniform distribution on hemisphere
 */
Vec3 randomHemisphereDirection(Vec3 normal) {
    // Generate random point on unit sphere using rejection sampling
    Vec3 dir;
    float lenSq;
    do {
        dir.x = uniform(-1.0f, 1.0f);
        dir.y = uniform(-1.0f, 1.0f);
        dir.z = uniform(-1.0f, 1.0f);
        lenSq = dir.lengthSquared();
    } while (lenSq > 1.0f || lenSq < 0.0001f);
    
    dir = dir.normalized();
    
    // Flip if in wrong hemisphere
    if (dir.dot(normal) < 0) {
        dir = -dir;
    }
    
    return dir;
}

/**
 * Compute shaded color using path tracing with random bounce rays
 * 
 * Color = emissive + diffuse * bounceColor * cosTheta
 * Terminates when hitting emissive surface (sky) or exceeding depth
 * 
 * Params:
 *   scene = Scene to trace rays in
 *   hit = Surface hit information
 *   depth = Current recursion depth
 *   maxDepth = Maximum bounce depth
 *   samples = Number of samples to average (reduces Monte Carlo variance)
 */
Vec3 shade(Scene scene, HitInfo hit, int depth = 0, int maxDepth = 3, int samples = 4) {
    // Average multiple samples to reduce Monte Carlo variance (only at top level)
    if (depth == 0 && samples > 1) {
        Vec3 colorSum = Vec3(0, 0, 0);
        foreach (s; 0 .. samples) {
            Vec3 sample = shade(scene, hit, 0, maxDepth, 1);  // Recursive call with samples=1
            colorSum = colorSum + sample;
        }
        return colorSum * (1.0f / samples);
    }
    
    if (!hit.hit) {
        return Vec3(0);
    }
    
    // Start with emissive contribution
    Vec3 color = hit.material.emissive;
    
    // If diffuse is significant and we haven't exceeded depth, trace bounce ray
    if (hit.material.diffuse.lengthSquared() > 0.001f && depth < maxDepth) {
        // Random direction in hemisphere around normal
        Vec3 bounceDir = randomHemisphereDirection(hit.normal);
        
        // Offset origin slightly to avoid self-intersection
        Vec3 bounceOrigin = hit.point + hit.normal * 0.001f;
        
        // Trace bounce ray
        HitInfo bounceHit = scene.trace(Ray(bounceOrigin, bounceDir));
        
        // Recursively shade the bounce hit
        Vec3 bounceColor = shade(scene, bounceHit, depth + 1, maxDepth);
        
        // Lambertian BRDF: diffuse * cos(theta) * bounceColor
        // cos(theta) = N · bounceDir (positive since we sampled in hemisphere)
        float cosTheta = hit.normal.dot(bounceDir);
        
        // Factor of 2 for hemisphere sampling energy conservation
        color = color + hit.material.diffuse * bounceColor * cosTheta * 2.0f;
    }
    
    // Clamp result to [0, 1]
    // yes the max/min is correct, think about ufcs
    color.x = color.x.max(0).min(1);
    color.y = color.y.max(0).min(1);
    color.z = color.z.max(0).min(1);
    
    return color;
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
    Material material1;  // Checkerboard color 1
    Material material2;  // Checkerboard color 2
    bool useCheckerboard;
    
    this(float height = 0.0f, Material mat = Material.diffuseColor(Vec3(0.8f, 0.8f, 0.8f))) {
        this.height = height;
        this.material1 = mat;
        this.material2 = mat;
        this.useCheckerboard = false;
    }
    
    /// Create a checkerboard plane with two materials
    static Plane checkerboard(float height, Material mat1, Material mat2) {
        auto p = new Plane(height, mat1);
        p.material2 = mat2;
        p.useCheckerboard = true;
        return p;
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
        
        Material mat = material1;
        if (useCheckerboard) {
            // Checkerboard pattern
            float scale = 1.0f;
            int cx = cast(int)floor(point.x / scale);
            int cz = cast(int)floor(point.z / scale);
            int pattern = (cx + cz) & 1;
            mat = (pattern == 0) ? material1 : material2;
        }
        
        return HitInfo(true, t, point, normal, mat);
    }
}

/**
 * Sky plane - inverted plane at high altitude with emissive material
 * Acts as environment lighting from above
 */
class SkyPlane : SceneNode {
    float height;
    Material material;
    
    this(float height = 100.0f, Vec3 skyColor = Vec3(0.5f, 0.7f, 1.0f)) {
        this.height = height;
        this.material = Material.emissiveColor(skyColor);
    }
    
    override HitInfo intersect(Ray ray, float tMin = 0.001f, float tMax = float.infinity) {
        // Only hit if ray is going UP (we're inside the sky dome)
        if (ray.direction.y <= 1e-8f) {
            return HitInfo.miss();
        }
        
        float t = (height - ray.origin.y) / ray.direction.y;
        
        if (t < tMin || t > tMax) {
            return HitInfo.miss();
        }
        
        Vec3 point = ray.at(t);
        Vec3 normal = Vec3(0, -1, 0);  // Pointing down (inward)
        
        return HitInfo(true, t, point, normal, material);
    }
}

/**
 * Sphere centered at position with given radius
 */
class Sphere : SceneNode {
    Vec3 center;
    float radius;
    Material material;
    
    this(Vec3 center, float radius, Material mat = Material.diffuseColor(Vec3(0.8f, 0.3f, 0.3f))) {
        this.center = center;
        this.radius = radius;
        this.material = mat;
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
        
        return HitInfo(true, t, point, normal, material);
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

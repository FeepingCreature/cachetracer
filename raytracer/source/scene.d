/**
 * Scene graph for SDF-based rendering
 */
module scene;

import vec3;
import std.math : fmod, floor;
import std.algorithm : min;

/**
 * Base class for scene objects
 */
abstract class SceneNode {
    /**
     * Signed distance function - returns distance to surface
     * Negative inside, positive outside, zero on surface
     */
    abstract float sdf(Vec3 p);
    
    /**
     * Surface color at point p
     */
    abstract Vec3 color(Vec3 p);
}

/**
 * Infinite plane at y = height
 */
class Plane : SceneNode {
    float height;
    
    this(float height = 0.0f) {
        this.height = height;
    }
    
    override float sdf(Vec3 p) {
        return p.y - height;
    }
    
    override Vec3 color(Vec3 p) {
        // Checkerboard pattern
        float scale = 1.0f;
        int cx = cast(int)floor(p.x / scale);
        int cz = cast(int)floor(p.z / scale);
        // Use bitwise AND to get 0 or 1 (handles negative coordinates correctly)
        int pattern = (cx + cz) & 1;
        
        if (pattern == 0) {
            return Vec3(0.2f, 0.2f, 0.2f);  // Dark squares
        } else {
            return Vec3(0.8f, 0.8f, 0.8f);  // Light squares
        }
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
     * Scene SDF - minimum distance to any object
     */
    float sdf(Vec3 p) {
        if (nodes.length == 0) return float.infinity;
        
        float minDist = nodes[0].sdf(p);
        foreach (node; nodes[1 .. $]) {
            minDist = min(minDist, node.sdf(p));
        }
        return minDist;
    }
    
    /**
     * Get color from the closest object
     */
    Vec3 color(Vec3 p) {
        if (nodes.length == 0) return Vec3(0, 0, 0);
        
        // Find closest node
        float minDist = nodes[0].sdf(p);
        size_t closestIdx = 0;
        
        foreach (i, node; nodes[1 .. $]) {
            float d = node.sdf(p);
            if (d < minDist) {
                minDist = d;
                closestIdx = i + 1;
            }
        }
        
        return nodes[closestIdx].color(p);
    }
}

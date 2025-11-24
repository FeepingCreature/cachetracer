/**
 * 3D vector math utilities
 */
module vec3;

import std.math : sqrt, abs, floor, cos, sin, tan;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    
    // Construction
    this(float x, float y, float z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }
    
    this(float v) {
        this.x = v;
        this.y = v;
        this.z = v;
    }
    
    // Arithmetic operators
    Vec3 opBinary(string op)(Vec3 other) const {
        static if (op == "+") {
            return Vec3(x + other.x, y + other.y, z + other.z);
        } else static if (op == "-") {
            return Vec3(x - other.x, y - other.y, z - other.z);
        } else static if (op == "*") {
            return Vec3(x * other.x, y * other.y, z * other.z);
        } else static if (op == "/") {
            return Vec3(x / other.x, y / other.y, z / other.z);
        }
    }
    
    Vec3 opBinary(string op)(float scalar) const {
        static if (op == "+") {
            return Vec3(x + scalar, y + scalar, z + scalar);
        } else static if (op == "-") {
            return Vec3(x - scalar, y - scalar, z - scalar);
        } else static if (op == "*") {
            return Vec3(x * scalar, y * scalar, z * scalar);
        } else static if (op == "/") {
            return Vec3(x / scalar, y / scalar, z / scalar);
        }
    }
    
    Vec3 opUnary(string op)() const {
        static if (op == "-") {
            return Vec3(-x, -y, -z);
        }
    }
    
    // Dot product
    float dot(Vec3 other) const {
        return x * other.x + y * other.y + z * other.z;
    }
    
    // Cross product
    Vec3 cross(Vec3 other) const {
        return Vec3(
            y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x
        );
    }
    
    // Length
    float length() const {
        return sqrt(x * x + y * y + z * z);
    }
    
    float lengthSquared() const {
        return x * x + y * y + z * z;
    }
    
    // Normalization
    Vec3 normalized() const {
        float len = length();
        if (len < 1e-8f) return Vec3(0, 0, 0);
        return this / len;
    }
    
    void normalize() {
        float len = length();
        if (len > 1e-8f) {
            x /= len;
            y /= len;
            z /= len;
        }
    }
    
    // Component-wise operations
    static Vec3 floor(Vec3 v) {
        return Vec3(.floor(v.x), .floor(v.y), .floor(v.z));
    }
    
    static Vec3 abs(Vec3 v) {
        return Vec3(.abs(v.x), .abs(v.y), .abs(v.z));
    }
    
    static Vec3 min(Vec3 a, Vec3 b) {
        import std.algorithm : min;
        return Vec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z));
    }
    
    static Vec3 max(Vec3 a, Vec3 b) {
        import std.algorithm : max;
        return Vec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z));
    }
}

// Helper for scalar * Vec3
Vec3 opBinaryRight(string op)(float scalar, Vec3 v) {
    static if (op == "*") {
        return v * scalar;
    }
}

/**
 * Camera for first-person controls
 */
module camera;

import glfw;

class Camera {
    float[3] position = [0.0f, 2.0f, 5.0f];
    float yaw = -90.0f;
    float pitch = -20.0f;
    float moveSpeed = 5.0f;
    float lookSpeed = 0.15f;  // Increased sensitivity for better responsiveness
    
    void processKeyboard(GLFWwindow* window, float deltaTime) {
        import std.math : cos, sin, PI;
        
        float yawRad = yaw * PI / 180.0f;
        float forward_x = cos(yawRad);
        float forward_z = sin(yawRad);
        
        // WASD movement in the horizontal plane
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
            position[0] += forward_x * moveSpeed * deltaTime;
            position[2] += forward_z * moveSpeed * deltaTime;
        }
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
            position[0] -= forward_x * moveSpeed * deltaTime;
            position[2] -= forward_z * moveSpeed * deltaTime;
        }
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
            position[0] -= forward_z * moveSpeed * deltaTime;
            position[2] += forward_x * moveSpeed * deltaTime;
        }
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
            position[0] += forward_z * moveSpeed * deltaTime;
            position[2] -= forward_x * moveSpeed * deltaTime;
        }
        
        // Vertical movement
        if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
            position[1] += moveSpeed * deltaTime;
        if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS)
            position[1] -= moveSpeed * deltaTime;
    }
    
    void processMouse(double xoffset, double yoffset) {
        yaw += xoffset * lookSpeed;
        pitch -= yoffset * lookSpeed;
        
        // Clamp pitch
        if (pitch > 89.0f) pitch = 89.0f;
        if (pitch < -89.0f) pitch = -89.0f;
    }
}

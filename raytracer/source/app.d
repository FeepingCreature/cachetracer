/**
 * GPU Raytracer using mvpgrad tensor library.
 */
module app;

import std.stdio;
import std.math;
import std.string;
import core.stdc.stdlib : exit;

// Import C headers via ImportC
import glfw;
import gl;

// Camera for first-person controls
struct Camera {
    float[3] position = [0.0f, 2.0f, 5.0f];
    float yaw = -90.0f;
    float pitch = -20.0f;
    float moveSpeed = 5.0f;
    float lookSpeed = 0.1f;
    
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

// Global state for mouse handling
__gshared Camera camera;
__gshared double lastX = 400.0;
__gshared double lastY = 300.0;
__gshared bool firstMouse = true;

extern(C) void mouseCallback(GLFWwindow* window, double xpos, double ypos) nothrow {
    if (firstMouse) {
        lastX = xpos;
        lastY = ypos;
        firstMouse = false;
    }
    
    double xoffset = xpos - lastX;
    double yoffset = ypos - lastY;
    lastX = xpos;
    lastY = ypos;
    
    camera.processMouse(xoffset, yoffset);
}

extern(C) void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) nothrow {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, GL_TRUE);
    }
}

GLuint compileShader(GLenum type, const(char)* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, null);
    glCompileShader(shader);
    
    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char[512] infoLog;
        glGetShaderInfoLog(shader, 512, null, infoLog.ptr);
        writeln("Shader compilation failed: ", infoLog);
        exit(1);
    }
    
    return shader;
}

GLuint createShaderProgram(const(char)* vertexSource, const(char)* fragmentSource) {
    GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexSource);
    GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentSource);
    
    GLuint program = glCreateProgram();
    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);
    glLinkProgram(program);
    
    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char[512] infoLog;
        glGetProgramInfoLog(program, 512, null, infoLog.ptr);
        writeln("Program linking failed: ", infoLog);
        exit(1);
    }
    
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
    
    return program;
}

void main()
{
    writeln("Raytracer starting...");
    
    // Initialize GLFW
    if (!glfwInit()) {
        writeln("Failed to initialize GLFW");
        exit(1);
    }
    
    // Request OpenGL 3.3 core profile
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    
    // Create window
    GLFWwindow* window = glfwCreateWindow(800, 600, "SDF Raytracer", null, null);
    if (!window) {
        writeln("Failed to create GLFW window");
        glfwTerminate();
        exit(1);
    }
    
    glfwMakeContextCurrent(window);
    glfwSetCursorPosCallback(window, &mouseCallback);
    glfwSetKeyCallback(window, &keyCallback);
    
    // Capture mouse
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    
    writeln("OpenGL Version: ", glGetString(GL_VERSION).fromStringz);
    
    // Vertex shader - simple fullscreen quad
    enum vertexShaderSource = q{
        #version 330 core
        layout (location = 0) in vec2 aPos;
        out vec2 fragCoord;
        void main() {
            fragCoord = aPos;
            gl_Position = vec4(aPos, 0.0, 1.0);
        }
    }.toStringz;
    
    // Fragment shader - SDF raymarching with checkerboard plane
    enum fragmentShaderSource = q{
        #version 330 core
        in vec2 fragCoord;
        out vec4 FragColor;
        
        uniform vec3 cameraPos;
        uniform float cameraYaw;
        uniform float cameraPitch;
        uniform vec2 resolution;
        
        // SDF for infinite plane at y=0
        float sdPlane(vec3 p) {
            return p.y;
        }
        
        // Scene SDF
        float scene(vec3 p) {
            return sdPlane(p);
        }
        
        // Raymarching
        float raymarch(vec3 ro, vec3 rd) {
            float t = 0.0;
            for (int i = 0; i < 100; i++) {
                vec3 p = ro + rd * t;
                float d = scene(p);
                if (d < 0.001) return t;
                if (t > 100.0) break;
                t += d;
            }
            return -1.0;
        }
        
        // Checkerboard pattern
        vec3 checkerboard(vec3 p) {
            float scale = 1.0;
            vec2 c = floor(p.xz / scale);
            float pattern = mod(c.x + c.y, 2.0);
            return pattern < 0.5 ? vec3(0.2) : vec3(0.8);
        }
        
        void main() {
            // Ray origin
            vec3 ro = cameraPos;
            
            // Calculate ray direction from camera angles
            float yaw = radians(cameraYaw);
            float pitch = radians(cameraPitch);
            
            vec3 forward = vec3(cos(pitch) * cos(yaw), sin(pitch), cos(pitch) * sin(yaw));
            vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
            vec3 up = cross(right, forward);
            
            // Convert fragment coord to NDC
            vec2 uv = fragCoord * 0.5 + 0.5;
            uv = uv * 2.0 - 1.0;
            uv.x *= resolution.x / resolution.y;
            
            // Ray direction with field of view
            float fov = 90.0;
            float fovScale = tan(radians(fov / 2.0));
            vec3 rd = normalize(forward + right * uv.x * fovScale + up * uv.y * fovScale);
            
            // Raymarch
            float t = raymarch(ro, rd);
            
            if (t > 0.0) {
                vec3 p = ro + rd * t;
                vec3 color = checkerboard(p);
                FragColor = vec4(color, 1.0);
            } else {
                // Sky color
                FragColor = vec4(0.5, 0.7, 1.0, 1.0);
            }
        }
    }.toStringz;
    
    GLuint shaderProgram = createShaderProgram(vertexShaderSource, fragmentShaderSource);
    
    // Fullscreen quad vertices
    float[] vertices = [
        -1.0f, -1.0f,
         1.0f, -1.0f,
         1.0f,  1.0f,
        -1.0f, -1.0f,
         1.0f,  1.0f,
        -1.0f,  1.0f
    ];
    
    GLuint VAO, VBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    
    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.length * float.sizeof, vertices.ptr, GL_STATIC_DRAW);
    
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * float.sizeof, cast(void*)0);
    glEnableVertexAttribArray(0);
    
    // Get uniform locations
    GLint cameraPosLoc = glGetUniformLocation(shaderProgram, "cameraPos");
    GLint cameraYawLoc = glGetUniformLocation(shaderProgram, "cameraYaw");
    GLint cameraPitchLoc = glGetUniformLocation(shaderProgram, "cameraPitch");
    GLint resolutionLoc = glGetUniformLocation(shaderProgram, "resolution");
    
    double lastTime = glfwGetTime();
    
    writeln("Controls: WASD to move, Space/Shift for up/down, Mouse to look, ESC to exit");
    
    // Main loop
    while (!glfwWindowShouldClose(window)) {
        // Time delta
        double currentTime = glfwGetTime();
        float deltaTime = cast(float)(currentTime - lastTime);
        lastTime = currentTime;
        
        // Process input
        camera.processKeyboard(window, deltaTime);
        
        // Get window size
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        glViewport(0, 0, width, height);
        
        // Clear screen
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        
        // Render
        glUseProgram(shaderProgram);
        glUniform3f(cameraPosLoc, camera.position[0], camera.position[1], camera.position[2]);
        glUniform1f(cameraYawLoc, camera.yaw);
        glUniform1f(cameraPitchLoc, camera.pitch);
        glUniform2f(resolutionLoc, cast(float)width, cast(float)height);
        
        glBindVertexArray(VAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    
    // Cleanup
    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteProgram(shaderProgram);
    
    glfwDestroyWindow(window);
    glfwTerminate();
    
    writeln("Raytracer shutdown complete");
}

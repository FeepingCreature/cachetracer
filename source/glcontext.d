/**
 * OpenGL context management for compute shader execution.
 * Uses EGL for headless, thread-safe contexts.
 */
module glcontext;

import egl;  // ImportC EGL header
import gl;   // ImportC OpenGL header
import std.stdio;
import std.string;
import std.format;

enum EGL_DEFAULT_DISPLAY = null;
enum EGL_NO_CONTEXT = null;
enum EGL_NO_SURFACE = null;

/**
 * RAII wrapper for OpenGL context.
 * Creates a headless EGL context suitable for compute shaders.
 * Thread-safe - each thread can create its own context.
 */
class GLContext
{
    private EGLDisplay display;
    private EGLContext context;
    private bool initialized = false;
    
    this()
    {
        // Serialize EGL initialization to avoid driver race conditions
        synchronized
        {
            // Get default display
            display = eglGetDisplay(cast(void*)EGL_DEFAULT_DISPLAY);
            if (display is null)
            {
                throw new Exception("Failed to get EGL display");
            }
            
            // Initialize EGL
            EGLint major, minor;
            if (!eglInitialize(display, &major, &minor))
            {
                throw new Exception("Failed to initialize EGL");
            }
            
            writeln("EGL initialized: ", major, ".", minor);
            
            // Choose config for OpenGL (not ES)
            EGLint[3] configAttribs = [
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_NONE
            ];
            
            EGLConfig config;
            EGLint numConfigs;
            if (!eglChooseConfig(display, configAttribs.ptr, &config, 1, &numConfigs) || numConfigs == 0)
            {
                eglTerminate(display);
                throw new Exception("Failed to choose EGL config");
            }
            
            // Bind OpenGL API (not ES)
            if (!eglBindAPI(EGL_OPENGL_API))
            {
                eglTerminate(display);
                throw new Exception("Failed to bind OpenGL API");
            }
            
            // Create OpenGL 4.3 Core context
            EGLint[7] contextAttribs = [
                EGL_CONTEXT_MAJOR_VERSION, 4,
                EGL_CONTEXT_MINOR_VERSION, 3,
                EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                EGL_NONE
            ];
            
            context = eglCreateContext(display, config, cast(void*)EGL_NO_CONTEXT, contextAttribs.ptr);
            if (context is null)
            {
                eglTerminate(display);
                throw new Exception("Failed to create EGL context (OpenGL 4.3 Core may not be supported)");
            }
            
            // Make context current (no surface needed for compute!)
            if (!eglMakeCurrent(display, cast(void*)EGL_NO_SURFACE, cast(void*)EGL_NO_SURFACE, context))
            {
                eglDestroyContext(display, context);
                eglTerminate(display);
                throw new Exception("Failed to make EGL context current");
            }
        }
        
        // OpenGL functions are available via GL_GLEXT_PROTOTYPES
        // Verify we have the version we need
        auto versionStr = fromStringz(cast(const char*)glGetString(GL_VERSION));
        writeln("  OpenGL Version String: ", versionStr);
        
        // Print GL info
        writeln("OpenGL Headless Context Created (EGL):");
        writeln("  Vendor: ", fromStringz(cast(const char*)glGetString(GL_VENDOR)));
        writeln("  Renderer: ", fromStringz(cast(const char*)glGetString(GL_RENDERER)));
        writeln("  Version: ", fromStringz(cast(const char*)glGetString(GL_VERSION)));
        writeln("  GLSL Version: ", fromStringz(cast(const char*)glGetString(GL_SHADING_LANGUAGE_VERSION)));
        
        initialized = true;
    }
    
    ~this()
    {
        if (initialized)
        {
            if (context !is null)
            {
                eglDestroyContext(display, context);
            }
            if (display !is null)
            {
                eglTerminate(display);
            }
        }
    }
    
    /**
     * Check for OpenGL errors and throw if any found.
     */
    void checkError(string location = __FILE__, int line = __LINE__)
    {
        GLenum err;
        while ((err = glGetError()) != GL_NO_ERROR)
        {
            string errorStr;
            switch (err)
            {
                case GL_INVALID_ENUM: errorStr = "GL_INVALID_ENUM"; break;
                case GL_INVALID_VALUE: errorStr = "GL_INVALID_VALUE"; break;
                case GL_INVALID_OPERATION: errorStr = "GL_INVALID_OPERATION"; break;
                case GL_OUT_OF_MEMORY: errorStr = "GL_OUT_OF_MEMORY"; break;
                case GL_INVALID_FRAMEBUFFER_OPERATION: errorStr = "GL_INVALID_FRAMEBUFFER_OPERATION"; break;
                default: errorStr = "UNKNOWN_ERROR"; break;
            }
            
            import std.format : format;
            throw new Exception(format!"OpenGL Error at %s:%d: %s (0x%04X)"(location, line, errorStr, err));
        }
    }
}

@("GLContext creation")
unittest
{
    scope ctx = new GLContext();
    writeln("GLContext test: Successfully created OpenGL 4.3+ headless context via EGL");
}

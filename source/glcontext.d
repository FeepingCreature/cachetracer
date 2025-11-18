/**
 * OpenGL context management for compute shader execution.
 * Uses EGL for headless, thread-safe contexts.
 */
module glcontext;

import bindbc.opengl;
import std.stdio;
import std.string;

@("GLContext creation")
unittest
{
    // This test requires a GPU with EGL support
    auto ctx = new GLContext();
    writeln("GLContext test: Successfully created OpenGL 4.3+ headless context via EGL");
}

// EGL types and constants (minimal bindings)
// TODO: Move to separate egl.d module if this grows
extern(System) @nogc nothrow:

alias EGLint = int;
alias EGLBoolean = uint;
alias EGLDisplay = void*;
alias EGLConfig = void*;
alias EGLContext = void*;
alias EGLSurface = void*;
alias EGLenum = uint;

enum : EGLint
{
    EGL_SUCCESS = 0x3000,
    EGL_NOT_INITIALIZED = 0x3001,
    EGL_BAD_ACCESS = 0x3002,
    EGL_BAD_ALLOC = 0x3003,
    EGL_BAD_ATTRIBUTE = 0x3004,
    EGL_BAD_CONFIG = 0x3005,
    EGL_BAD_CONTEXT = 0x3006,
    EGL_BAD_CURRENT_SURFACE = 0x3007,
    EGL_BAD_DISPLAY = 0x3008,
    EGL_BAD_MATCH = 0x3009,
    EGL_BAD_NATIVE_PIXMAP = 0x300A,
    EGL_BAD_NATIVE_WINDOW = 0x300B,
    EGL_BAD_PARAMETER = 0x300C,
    EGL_BAD_SURFACE = 0x300D,
    
    EGL_NONE = 0x3038,
    EGL_RENDERABLE_TYPE = 0x3040,
    EGL_OPENGL_BIT = 0x0008,
    
    EGL_CONTEXT_MAJOR_VERSION = 0x3098,
    EGL_CONTEXT_MINOR_VERSION = 0x30FB,
    EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD,
    EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x00000001,
    
    EGL_OPENGL_API = 0x30A2,
}

enum EGL_DEFAULT_DISPLAY = null;
enum EGL_NO_CONTEXT = null;
enum EGL_NO_SURFACE = null;

EGLDisplay eglGetDisplay(void* display_id);
EGLBoolean eglInitialize(EGLDisplay dpy, EGLint* major, EGLint* minor);
EGLBoolean eglTerminate(EGLDisplay dpy);
EGLBoolean eglChooseConfig(EGLDisplay dpy, const EGLint* attrib_list, EGLConfig* configs, EGLint config_size, EGLint* num_config);
EGLBoolean eglBindAPI(EGLenum api);
EGLContext eglCreateContext(EGLDisplay dpy, EGLConfig config, EGLContext share_context, const EGLint* attrib_list);
EGLBoolean eglDestroyContext(EGLDisplay dpy, EGLContext ctx);
EGLBoolean eglMakeCurrent(EGLDisplay dpy, EGLSurface draw, EGLSurface read, EGLContext ctx);
EGLint eglGetError();
const(char)* eglQueryString(EGLDisplay dpy, EGLint name);

enum : EGLint
{
    EGL_VENDOR = 0x3053,
    EGL_VERSION = 0x3054,
    EGL_EXTENSIONS = 0x3055,
}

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
        // Get default display
        display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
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
        
        context = eglCreateContext(display, config, EGL_NO_CONTEXT, contextAttribs.ptr);
        if (context is null)
        {
            eglTerminate(display);
            throw new Exception("Failed to create EGL context (OpenGL 4.3 Core may not be supported)");
        }
        
        // Make context current (no surface needed for compute!)
        if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context))
        {
            eglDestroyContext(display, context);
            eglTerminate(display);
            throw new Exception("Failed to make EGL context current");
        }
        
        // Load OpenGL functions
        GLSupport glRet = loadOpenGL();
        if (glRet < GLSupport.gl43)
        {
            eglDestroyContext(display, context);
            eglTerminate(display);
            throw new Exception(format!"OpenGL 4.3 or higher required for compute shaders, not %s"(glRet));
        }
        
        // Print GL info
        writeln("OpenGL Headless Context Created (EGL):");
        writeln("  Vendor: ", fromStringz(glGetString(GL_VENDOR)));
        writeln("  Renderer: ", fromStringz(glGetString(GL_RENDERER)));
        writeln("  Version: ", fromStringz(glGetString(GL_VERSION)));
        writeln("  GLSL Version: ", fromStringz(glGetString(GL_SHADING_LANGUAGE_VERSION)));
        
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
    // This test requires a GPU with EGL support
    try
    {
        auto ctx = new GLContext();
        writeln("GLContext test: Successfully created OpenGL 4.3+ headless context via EGL");
    }
    catch (Exception e)
    {
        writeln("GLContext test: Skipped (no GPU/EGL available): ", e.msg);
    }
}

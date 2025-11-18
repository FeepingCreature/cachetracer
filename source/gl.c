/* Minimal OpenGL bindings for D ImportC */
#ifndef GL_H
#define GL_H

#include <GL/gl.h>
#include <GL/glext.h>

/* Ensure compute shader constants are defined */
#ifndef GL_COMPUTE_SHADER
#define GL_COMPUTE_SHADER 0x91B9
#endif

#ifndef GL_SHADER_STORAGE_BUFFER
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#endif

#ifndef GL_SHADER_STORAGE_BARRIER_BIT
#define GL_SHADER_STORAGE_BARRIER_BIT 0x00002000
#endif

#endif /* GL_H */

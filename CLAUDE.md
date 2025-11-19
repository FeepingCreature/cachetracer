# Coding Guidelines for TinyGrad-D

## Error Handling Philosophy

### Never Skip Tests or Features
- If something should work, it must never be skipped with try-except hedging
- Tests that fail should fail loudly and clearly
- Don't write code like:
  ```d
  try {
      auto ctx = new GLContext();
      // ... test code ...
  } catch (Exception e) {
      writeln("Test skipped: ", e.msg);  // ❌ WRONG
  }
  ```

### Platform-Specific Code
- If something absolutely does not work on a platform, use **static compilation** to exclude it
- Use `version()` blocks for platform-specific code:
  ```d
  version(linux) {
      // Linux-specific implementation
  } else version(Windows) {
      // Windows-specific implementation
  } else {
      static assert(false, "Platform not supported");
  }
  ```

### No Fallback Chains
- Don't try one method, catch the error, then try another method
- Bad pattern:
  ```d
  try {
      return methodA();
  } catch (Exception e) {
      return methodB();  // ❌ WRONG
  }
  ```
- Good pattern:
  ```d
  version(HasFeatureA) {
      return methodA();
  } else {
      return methodB();
  }
  ```

### Fail Fast and Loud
- If a required feature is missing, fail at compile time or startup
- Use `static assert` for compile-time checks
- Use clear error messages that explain what's missing and how to fix it
- Example:
  ```d
  static assert(hasOpenGL, "OpenGL 4.3+ required. Install graphics drivers.");
  ```

## Testing Philosophy

### All Tests Must Pass or Fail Clearly
- A test should either:
  1. Pass (feature works correctly)
  2. Fail with a clear error message (feature is broken)
  3. Not compile (feature not available on this platform - use `version()`)

### No Silent Skips
- Never silently skip tests
- If a test can't run, it should not compile on that platform
- Use `version()` blocks to conditionally compile tests:
  ```d
  version(HasOpenGL) {
      @("OpenGL test")
      unittest {
          // Test code that requires OpenGL
      }
  }
  ```

## Version Identifiers

### HasOpenGL
- Defined when OpenGL 4.3+ compute shader support is available
- Used to conditionally compile GPU backend tests
- Set in `dub.json` versions array
- If not defined, GPU tests will not compile (not skip at runtime)

Example usage:
```d
version(HasOpenGL) {
    @("GPU test")
    unittest {
        auto backend = new GLBackend();
        // ... test code ...
    }
}
```

## Summary

**Golden Rules:**
1. ✅ Use `version()` for platform differences
2. ✅ Use `static assert` for compile-time requirements
3. ✅ Fail fast with clear error messages
4. ❌ Never catch exceptions to skip functionality
5. ❌ Never silently skip tests
6. ❌ Never try multiple methods with fallback chains

**Version Identifiers:**
- `HasOpenGL` - OpenGL 4.3+ compute shader support available

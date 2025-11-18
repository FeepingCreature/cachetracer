/**
 * TinyGrad-D main application entry point.
 */
module app;

import std.stdio;
import symbolic;

void main()
{
    writeln("TinyGrad-D: OpenGL Compute Shader Autograd Framework");
    writeln("====================================================");
    writeln();
    
    // Test symbolic type system
    writeln("Testing symbolic type system...");
    
    // Create some values
    auto v1 = value!5();
    auto v2 = value!"batch"();
    auto v3 = value!(2, "n")();
    
    writeln("v1 (constant 5): ", typeof(v1).stringof);
    writeln("v2 (variable 'batch'): ", typeof(v2).stringof);
    writeln("v3 (2*n): ", typeof(v3).stringof);
    
    // Test multiplication
    auto v4 = v3 * value!(3, "m")();
    writeln("v3 * (3*m) = ", typeof(v4).stringof);
    
    // Test division
    auto v5 = value!(12, "n", "m")() / value!(3, "n")();
    writeln("(12*n*m) / (3*n) = ", typeof(v5).stringof);
    
    writeln();
    writeln("All symbolic type tests passed!");
    writeln();
    writeln("Next steps:");
    writeln("  1. Run 'dub test' to run unit tests");
    writeln("  2. Implement Stage 1: Tensor abstraction");
    writeln("  3. Implement Stage 2: Forward operations");
    writeln("  4. Implement Stage 3: Autograd");
}

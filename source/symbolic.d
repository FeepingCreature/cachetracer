/**
 * Compile-time symbolic type system for shape safety.
 * 
 * This module provides a Value type that represents symbolic mathematical expressions
 * at compile time, enabling type-safe tensor shape checking.
 */
module symbolic;

import std.algorithm : sort;
import std.conv : to;

/**
 * Canonicalize arguments at compile time using CTFE.
 * Returns a string that can be mixed in to create the canonical Value type.
 */
string _canonicalize(T...)()
{
    long coeff = 1;
    string[] vars;
    
    // Separate integers and variables
    static foreach (arg; T)
    {
        static if (is(typeof(arg) : long))
        {
            coeff *= arg;
        }
        else static if (is(typeof(arg) == string))
        {
            vars ~= arg;
        }
        else
        {
            static assert(false, "Value arguments must be integers or string variables");
        }
    }
    
    // Sort variables alphabetically
    sort(vars);
    
    // Build the canonical type string
    string result = "Value!(";
    result ~= coeff.to!string;
    
    foreach (var; vars)
    {
        result ~= `, "` ~ var ~ `"`;
    }
    
    result ~= ")";
    return result;
}

/**
 * Helper function to create a canonicalized Value.
 * This is the main entry point for creating Values.
 * Use as: value!(args)()
 */
template value(T...)
{
    auto value()
    {
        mixin("return " ~ _canonicalize!T() ~ "();");
    }
}

/**
 * Symbolic value type representing products of integers and variables.
 * 
 * Internally represented as (coefficient, variables[]) where:
 * - coefficient is a long integer
 * - variables is a sorted array of variable names
 * 
 * Examples:
 *   Value!5                    - constant 5 (coefficient=5, vars=[])
 *   Value!(1, "batch")         - variable "batch" (coefficient=1, vars=["batch"])
 *   Value!(4, "m", "n")        - 4 * m * n (coefficient=4, vars=["m", "n"])
 * 
 * All Values should be created through the value!(...)() helper to ensure canonicalization.
 */
struct Value(long coeff, string[] vars...)
{
    enum long coefficient = coeff;
    enum string[] variables = [vars];
    
    /**
     * Check if this Value contains a specific variable.
     */
    static bool hasVariable(string varName)
    {
        foreach (v; variables)
        {
            if (v == varName)
                return true;
        }
        return false;
    }
    
    /**
     * String representation for debugging.
     */
    static string toString()
    {
        if (variables.length == 0)
            return coefficient.to!string;
        
        string result = "";
        if (coefficient != 1)
            result = coefficient.to!string ~ "*";
        
        foreach (i, var; variables)
        {
            if (i > 0) result ~= "*";
            result ~= var;
        }
        
        return result;
    }
    
    /**
     * Multiplication operator.
     */
    auto opBinary(string op, long rhsCoeff, string[] rhsVars...)(Value!(rhsCoeff, rhsVars) rhs) const
        if (op == "*")
    {
        // Multiply coefficients and combine variables
        enum newCoeff = coefficient * rhsCoeff;
        
        // Combine and sort variables at compile time
        string[] combinedVars;
        static foreach (v; variables)
            combinedVars ~= v;
        static foreach (v; rhsVars)
            combinedVars ~= v;
        sort(combinedVars);
        
        // Build result type string
        string resultStr = "Value!(";
        resultStr ~= newCoeff.to!string;
        foreach (v; combinedVars)
        {
            resultStr ~= `, "` ~ v ~ `"`;
        }
        resultStr ~= ")";
        
        mixin("return " ~ resultStr ~ "();");
    }
    
    /**
     * Division operator with cancellation.
     */
    auto opBinary(string op, long rhsCoeff, string[] rhsVars...)(Value!(rhsCoeff, rhsVars) rhs) const
        if (op == "/")
    {
        // Check coefficient division
        static assert(coefficient % rhsCoeff == 0,
            "Cannot divide " ~ coefficient.stringof ~ " by " ~ rhsCoeff.stringof ~ 
            " - result is not an integer");
        
        enum resultCoeff = coefficient / rhsCoeff;
        
        // Cancel variables
        string[] resultVars = variables.dup;
        foreach (rhsVar; rhsVars)
        {
            bool found = false;
            foreach (i, lhsVar; resultVars)
            {
                if (lhsVar == rhsVar)
                {
                    // Remove this variable (cancel it)
                    resultVars = resultVars[0..i] ~ resultVars[i+1..$];
                    found = true;
                    break;
                }
            }
            
            static assert(found,
                "Cannot divide by variable '" ~ rhsVar ~ "' - not present in dividend");
        }
        
        // Build result using mixin
        string resultStr = "Value!(";
        resultStr ~= resultCoeff.to!string;
        foreach (var; resultVars)
        {
            resultStr ~= `, "` ~ var ~ `"`;
        }
        resultStr ~= ")";
        
        mixin("return " ~ resultStr ~ "();");
    }
    
    /**
     * Addition operator (only for equal types).
     */
    auto opBinary(string op, long rhsCoeff, string[] rhsVars...)(Value!(rhsCoeff, rhsVars) rhs) const
        if (op == "+")
    {
        // Check that variables match
        static assert(variables == rhsVars,
            "Cannot add different symbolic values: " ~ 
            toString() ~ " + " ~ Value!(rhsCoeff, rhsVars).toString());
        
        // Add coefficients
        enum newCoeff = coefficient + rhsCoeff;
        
        // Build result
        string resultStr = "Value!(";
        resultStr ~= newCoeff.to!string;
        foreach (var; variables)
        {
            resultStr ~= `, "` ~ var ~ `"`;
        }
        resultStr ~= ")";
        
        mixin("return " ~ resultStr ~ "();");
    }
    
    /**
     * Subtraction operator (only for equal types).
     */
    auto opBinary(string op, long rhsCoeff, string[] rhsVars...)(Value!(rhsCoeff, rhsVars) rhs) const
        if (op == "-")
    {
        // Check that variables match
        static assert(variables == rhsVars,
            "Cannot subtract different symbolic values: " ~ 
            toString() ~ " - " ~ Value!(rhsCoeff, rhsVars).toString());
        
        // Subtract coefficients
        enum newCoeff = coefficient - rhsCoeff;
        
        // Build result
        string resultStr = "Value!(";
        resultStr ~= newCoeff.to!string;
        foreach (var; variables)
        {
            resultStr ~= `, "` ~ var ~ `"`;
        }
        resultStr ~= ")";
        
        mixin("return " ~ resultStr ~ "();");
    }
    
    /**
     * Equality comparison.
     */
    bool opEquals(long rhsCoeff, string[] rhsVars...)(Value!(rhsCoeff, rhsVars) rhs) const
    {
        return coefficient == rhsCoeff && variables == rhsVars;
    }
}

// Unit tests
unittest
{
    // Test basic constant
    static assert(is(typeof(value!5()) == Value!5));
    
    // Test basic variable
    static assert(is(typeof(value!"n"()) == Value!(1, "n")));
    
    // Test product with canonicalization
    static assert(is(typeof(value!(2, 3, "n")()) == Value!(6, "n")));
    
    // Test variable sorting
    static assert(is(typeof(value!("z", "a", "m")()) == Value!(1, "a", "m", "z")));
    
    // Test mixed
    static assert(is(typeof(value!(4, "foo", 2, "bar")()) == Value!(8, "bar", "foo")));
    
    // Test multiplication
    static assert(is(typeof(value!(2, "n")() * value!(3, "m")()) == Value!(6, "m", "n")));
    static assert(is(typeof(value!4() * value!"batch"()) == Value!(4, "batch")));
    
    // Test division with cancellation
    static assert(is(typeof(value!(6, "n")() / value!2()) == Value!(3, "n")));
    static assert(is(typeof(value!(4, "n")() / value!"n"()) == Value!4));
    static assert(is(typeof(value!(12, "m", "n")() / value!(3, "n")()) == Value!(4, "m")));
    
    // Test addition (same type)
    static assert(is(typeof(value!(2, "n")() + value!(3, "n")()) == Value!(5, "n")));
    static assert(is(typeof(value!4() + value!3()) == Value!7));
    
    // Test subtraction (same type)
    static assert(is(typeof(value!(5, "n")() - value!(2, "n")()) == Value!(3, "n")));
    
    // Test equality
    static assert(value!(4, "n")() == value!(4, "n")());
    static assert(value!(2, "n")() != value!(3, "n")());
    
    // Test helper functions
    static assert(Value!(6, "m", "n").coefficient == 6);
    static assert(Value!(6, "m", "n").variables == ["m", "n"]);
    static assert(Value!(6, "m", "n").hasVariable("n"));
    static assert(!Value!(6, "m", "n").hasVariable("k"));
}

// Compile-time error tests (commented out, would fail compilation)
/+
unittest
{
    // These should fail at compile time:
    
    // Cannot divide by non-factor
    // auto x = value!"n" / value!"m";
    
    // Cannot divide with non-integer result
    // auto y = value!5 / value!7;
    
    // Cannot add different symbolic values
    // auto z = value!"n" + value!"m";
    
    // Cannot add symbolic and constant
    // auto w = value!(2, "n") + value!3;
}
+/

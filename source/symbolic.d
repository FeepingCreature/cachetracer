/**
 * Compile-time symbolic type system for shape safety.
 * 
 * This module provides a Value type that represents symbolic mathematical expressions
 * at compile time, enabling type-safe tensor shape checking.
 */
module symbolic;

import std.traits : isIntegral;
import std.meta : AliasSeq;
import std.algorithm : sort;
import std.conv : to;
import std.array : array;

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
    
    if (vars.length == 0)
    {
        // Pure constant
        result ~= coeff.to!string;
    }
    else if (coeff == 1)
    {
        // Variables only (omit coefficient of 1)
        foreach (i, var; vars)
        {
            if (i > 0) result ~= ", ";
            result ~= `"` ~ var ~ `"`;
        }
    }
    else
    {
        // Coefficient and variables
        result ~= coeff.to!string;
        foreach (var; vars)
        {
            result ~= `, "` ~ var ~ `"`;
        }
    }
    
    result ~= ")";
    return result;
}

/**
 * Helper function to create a canonicalized Value.
 * This is the main entry point for creating Values.
 */
template value(T...)
{
    mixin("alias value = " ~ _canonicalize!T() ~ ";");
}

/**
 * Symbolic value type representing products of integers and variables.
 * 
 * Examples:
 *   Value!5                    - constant 5
 *   Value!"batch"              - variable "batch"
 *   Value!(4, "n", "m")        - 4 * n * m
 * 
 * All Values should be created through the value!(...) helper to ensure canonicalization.
 * Direct construction of Value is allowed but may not be in canonical form.
 */
struct Value(Args...)
{
    alias CanonicalArgs = Args;
    
    /**
     * Get the integer coefficient.
     */
    static long coefficient()
    {
        long coeff = 1;
        static foreach (arg; Args)
        {
            static if (is(typeof(arg) : long))
            {
                coeff *= arg;
            }
        }
        return coeff;
    }
    
    /**
     * Get the list of variables as a string array.
     */
    static string[] variables()
    {
        string[] vars;
        static foreach (arg; Args)
        {
            static if (is(typeof(arg) == string))
            {
                vars ~= arg;
            }
        }
        return vars;
    }
    
    /**
     * Check if this Value contains a specific variable.
     */
    static bool hasVariable(string varName)
    {
        static foreach (arg; Args)
        {
            static if (is(typeof(arg) == string))
            {
                if (arg == varName)
                    return true;
            }
        }
        return false;
    }
    
    /**
     * String representation for debugging.
     */
    static string toString()
    {
        import std.conv : text;
        
        long coeff = coefficient();
        string[] vars = variables();
        
        if (vars.length == 0)
            return coeff.to!string;
        
        string result = "";
        if (coeff != 1)
            result = coeff.to!string ~ "*";
        
        foreach (i, var; vars)
        {
            if (i > 0) result ~= "*";
            result ~= var;
        }
        
        return result;
    }
    
    /**
     * Multiplication operator.
     */
    auto opBinary(string op, RhsArgs...)(Value!RhsArgs rhs) const
        if (op == "*")
    {
        // Combine all arguments and canonicalize
        return value!(Args, RhsArgs);
    }
    
    /**
     * Division operator with cancellation.
     */
    auto opBinary(string op, RhsArgs...)(Value!RhsArgs rhs) const
        if (op == "/")
    {
        // Build lists of what we have and what we're dividing by
        long lhsCoeff = coefficient();
        string[] lhsVars = variables();
        
        long rhsCoeff = Value!RhsArgs.coefficient();
        string[] rhsVars = Value!RhsArgs.variables();
        
        // Check coefficient division
        static assert(lhsCoeff % rhsCoeff == 0,
            "Cannot divide " ~ lhsCoeff.stringof ~ " by " ~ rhsCoeff.stringof ~ 
            " - result is not an integer");
        
        long resultCoeff = lhsCoeff / rhsCoeff;
        
        // Cancel variables
        string[] resultVars = lhsVars.dup;
        foreach (rhsVar; rhsVars)
        {
            bool found = false;
            foreach (i, ref lhsVar; resultVars)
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
        string resultStr = "value!(";
        if (resultCoeff != 1 || resultVars.length == 0)
        {
            resultStr ~= resultCoeff.to!string;
            if (resultVars.length > 0)
                resultStr ~= ", ";
        }
        foreach (i, var; resultVars)
        {
            if (i > 0) resultStr ~= ", ";
            resultStr ~= `"` ~ var ~ `"`;
        }
        resultStr ~= ")";
        
        mixin("return " ~ resultStr ~ ";");
    }
    
    /**
     * Addition operator (only for equal types).
     */
    auto opBinary(string op, RhsArgs...)(Value!RhsArgs rhs) const
        if (op == "+")
    {
        // Check that types are equal
        static assert(is(value!Args == value!RhsArgs),
            "Cannot add different symbolic values: " ~ 
            value!Args.toString() ~ " + " ~ value!RhsArgs.toString());
        
        // Add coefficients
        long newCoeff = coefficient() + Value!RhsArgs.coefficient();
        string[] vars = variables();
        
        // Build result
        string resultStr = "value!(";
        if (newCoeff != 1 || vars.length == 0)
        {
            resultStr ~= newCoeff.to!string;
            if (vars.length > 0)
                resultStr ~= ", ";
        }
        foreach (i, var; vars)
        {
            if (i > 0) resultStr ~= ", ";
            resultStr ~= `"` ~ var ~ `"`;
        }
        resultStr ~= ")";
        
        mixin("return " ~ resultStr ~ ";");
    }
    
    /**
     * Subtraction operator (only for equal types).
     */
    auto opBinary(string op, RhsArgs...)(Value!RhsArgs rhs) const
        if (op == "-")
    {
        // Check that types are equal
        static assert(is(value!Args == value!RhsArgs),
            "Cannot subtract different symbolic values: " ~ 
            value!Args.toString() ~ " - " ~ value!RhsArgs.toString());
        
        // Subtract coefficients
        long newCoeff = coefficient() - Value!RhsArgs.coefficient();
        string[] vars = variables();
        
        // Build result
        string resultStr = "value!(";
        if (newCoeff != 1 || vars.length == 0)
        {
            resultStr ~= newCoeff.to!string;
            if (vars.length > 0)
                resultStr ~= ", ";
        }
        foreach (i, var; vars)
        {
            if (i > 0) resultStr ~= ", ";
            resultStr ~= `"` ~ var ~ `"`;
        }
        resultStr ~= ")";
        
        mixin("return " ~ resultStr ~ ";");
    }
    
    /**
     * Equality comparison.
     */
    bool opEquals(RhsArgs...)(Value!RhsArgs rhs) const
    {
        return is(value!Args == value!RhsArgs);
    }
}

// Unit tests
unittest
{
    // Test basic constant
    static assert(is(value!5 == Value!5));
    
    // Test basic variable
    static assert(is(value!"n" == Value!"n"));
    
    // Test product with canonicalization
    static assert(is(value!(2, 3, "n") == Value!(6, "n")));
    
    // Test variable sorting
    static assert(is(value!("z", "a", "m") == Value!("a", "m", "z")));
    
    // Test mixed
    static assert(is(value!(4, "foo", 2, "bar") == Value!(8, "bar", "foo")));
    
    // Test coefficient of 1 omission
    static assert(is(value!(1, "n") == Value!"n"));
    
    // Test multiplication
    static assert(is(value!(2, "n") * value!(3, "m") == value!(6, "m", "n")));
    static assert(is(value!4 * value!"batch" == value!(4, "batch")));
    
    // Test division with cancellation
    static assert(is(value!(6, "n") / value!2 == value!(3, "n")));
    static assert(is(value!(4, "n") / value!"n" == value!4));
    static assert(is(value!(12, "m", "n") / value!(3, "n") == value!(4, "m")));
    
    // Test addition (same type)
    static assert(is(value!(2, "n") + value!(3, "n") == value!(5, "n")));
    static assert(is(value!4 + value!3 == value!7));
    
    // Test subtraction (same type)
    static assert(is(value!(5, "n") - value!(2, "n") == value!(3, "n")));
    
    // Test equality
    static assert(value!(4, "n") == value!(4, "n"));
    static assert(value!(2, "n") != value!(3, "n"));
    
    // Test helper functions
    static assert(value!(6, "n", "m").coefficient() == 6);
    static assert(value!(6, "n", "m").variables() == ["m", "n"]);
    static assert(value!(6, "n", "m").hasVariable("n"));
    static assert(!value!(6, "n", "m").hasVariable("k"));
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

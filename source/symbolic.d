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
 * Symbolic value type representing products of integers and variables.
 * 
 * This is a VALUE STRUCT - instances are used as template parameters.
 * 
 * Internally represented as (coefficient, variables[]) where:
 * - coefficient is a long integer
 * - variables is a sorted array of variable names
 * 
 * Examples:
 *   Value(5)                    - constant 5
 *   Value(1, ["batch"])         - variable "batch"
 *   Value(4, ["m", "n"])        - 4 * m * n
 */
struct Value
{
    long coefficient = 1;
    string[] variables = [];
    
    /**
     * Check if this Value contains a specific variable.
     */
    bool hasVariable(string varName) const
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
    string toString() const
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
     * Equality comparison (for CTFE template matching).
     */
    bool opEquals(const Value other) const
    {
        return coefficient == other.coefficient && variables == other.variables;
    }
    
    /**
     * Multiplication operator.
     */
    Value opBinary(string op)(Value rhs) const
        if (op == "*")
    {
        // Multiply coefficients and combine variables
        long newCoeff = coefficient * rhs.coefficient;
        
        // Combine and sort variables
        string[] combinedVars = variables ~ rhs.variables;
        sort(combinedVars);
        
        return Value(newCoeff, combinedVars);
    }
    
    /**
     * Division operator with cancellation.
     */
    Value opBinary(string op)(Value rhs) const
        if (op == "/")
    {
        // Check coefficient division
        assert(coefficient % rhs.coefficient == 0,
            "Cannot divide " ~ coefficient.to!string ~ " by " ~ rhs.coefficient.to!string ~ 
            " - result is not an integer");
        
        long resultCoeff = coefficient / rhs.coefficient;
        
        // Cancel variables
        string[] resultVars = variables.dup;
        foreach (rhsVar; rhs.variables)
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

            assert(found,
                "Cannot divide by variable '" ~ rhsVar ~ "' - not present in dividend");
        }
        return Value(resultCoeff, resultVars);
    }
    
    /**
     * Addition operator (only for equal types).
     */
    Value opBinary(string op)(Value rhs) const
        if (op == "+")
    {
        // Check that variables match
        assert(variables == rhs.variables,
            "Cannot add different symbolic values: " ~ 
            toString() ~ " + " ~ rhs.toString());
        
        // Add coefficients
        return Value(coefficient + rhs.coefficient, variables);
    }
    
    /**
     * Subtraction operator (only for equal types).
     */
    Value opBinary(string op)(Value rhs) const
        if (op == "-")
    {
        // Check that variables match
        assert(variables == rhs.variables,
            "Cannot subtract different symbolic values: " ~ 
            toString() ~ " - " ~ rhs.toString());
        
        return Value(coefficient - rhs.coefficient, variables);
    }
}

/**
 * Helper function to create a canonicalized Value at compile time.
 * This is the main entry point for creating Values.
 * Use as: value!5 or value!"batch" or value!(2, "n")
 */
template value(T...)
{
    static if (T.length == 1 && is(typeof(T[0]) : long))
    {
        // Single integer: value!5
        enum value = Value(T[0], []);
    }
    else static if (T.length == 1 && is(typeof(T[0]) == string))
    {
        // Single variable: value!"batch"
        enum value = Value(1, [T[0]]);
    }
    else
    {
        // Multiple arguments: value!(2, "n", "m")
        enum value = {
            long coeff = 1;
            string[] vars;
            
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
            
            return Value(coeff, vars);
        }();
    }
}

@("Value basic types")
unittest
{
    // Test basic constant
    static assert(value!5 == Value(5, []));
    
    // Test basic variable
    static assert(value!"n" == Value(1, ["n"]));
    
    // Test product with canonicalization
    static assert(value!(2, 3, "n") == Value(6, ["n"]));
    
    // Test variable sorting
    static assert(value!("z", "a", "m") == Value(1, ["a", "m", "z"]));
    
    // Test mixed
    static assert(value!(4, "foo", 2, "bar") == Value(8, ["bar", "foo"]));
}

@("Value multiplication")
unittest
{
    static assert(value!(2, "n") * value!(3, "m") == Value(6, ["m", "n"]));
    static assert(value!4 * value!"batch" == Value(4, ["batch"]));
}

@("Value division with cancellation")
unittest
{
    static assert(value!(6, "n") / value!2 == Value(3, ["n"]));
    static assert(value!(4, "n") / value!"n" == Value(4, cast(string[])[]));
    static assert(value!(12, "m", "n") / value!(3, "n") == Value(4, ["m"]));
}

@("Value addition and subtraction")
unittest
{
    // Test addition (same type)
    static assert(value!(2, "n") + value!(3, "n") == Value(5, ["n"]));
    static assert(value!4 + value!3 == Value(7, cast(string[])[]));
    
    // Test subtraction (same type)
    static assert(value!(5, "n") - value!(2, "n") == Value(3, ["n"]));
}

@("Value equality and helper functions")
unittest
{
    // Test equality
    static assert(value!(4, "n") == value!(4, "n"));
    static assert(value!(2, "n") != value!(3, "n"));
    
    // Test helper functions
    static assert(value!(6, "m", "n").coefficient == 6);
    static assert(value!(6, "m", "n").variables == ["m", "n"]);
    static assert(value!(6, "m", "n").hasVariable("n"));
    static assert(!value!(6, "m", "n").hasVariable("k"));
}

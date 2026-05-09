package com.oswaldo.util;

public class DataSet {

    public static double[][] getXORInputs() {
        return new double[][] {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };
    }

    public static double[][] getXOROutputs() {
        return new double[][] {
            {0},
            {1},
            {1},
            {0}
        };
    }
}

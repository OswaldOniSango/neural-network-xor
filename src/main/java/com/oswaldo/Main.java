package com.oswaldo;

import com.oswaldo.model.NeuralNetwork;
import com.oswaldo.util.DataSet;

public class Main {
    public static void main(String[] args) {
            NeuralNetwork nn = new NeuralNetwork(2, 2, 1);

            double[][] trainingInputs = DataSet.getXORInputs();

            double[][] trainingOutputs = DataSet.getXOROutputs();

            nn.train(trainingInputs, trainingOutputs, 10000, 0.1);

            //test
            for (int i = 0; i < trainingInputs.length; i++) {
                double[] output = nn.predict(trainingInputs[i]);
                System.out.printf("Input: %s, Output: %.4f%n", java.util.Arrays.toString(trainingInputs[i]), output[0]);
            }
    }
}
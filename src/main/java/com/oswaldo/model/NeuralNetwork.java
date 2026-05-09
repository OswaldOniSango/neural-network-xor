package com.oswaldo.model;

import java.io.Serializable;

public class NeuralNetwork implements Serializable {

    private static final long serialVersionUID = 1L;
    int inputSize;
    int hiddenSize;
    int outputSize;

    double[][] weightsInputHidden;
    double[] biasHidden;
    double[][] weightsHiddenOutput;
    double[] biasOutput;

    public NeuralNetwork(int inputSize, int hiddenSize, int outputSize) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;

        this.weightsInputHidden = new double[inputSize][hiddenSize];
        this.biasHidden = new double[hiddenSize];
        this.weightsHiddenOutput = new double[hiddenSize][outputSize];
        this.biasOutput = new double[outputSize];

        initializeWeights(inputSize, hiddenSize, outputSize);
    }

    private void initializeWeights(int inputSize, int hiddenSize, int outputSize) {
        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                weightsInputHidden[i][j] = Math.random() * 2 - 1; // [-1, 1]
            }
        }

        for (int j = 0; j < hiddenSize; j++) {
            biasHidden[j] = Math.random() * 2 - 1; // [-1, 1]
        }

        for (int j = 0; j < hiddenSize; j++) {
            for (int k = 0; k < outputSize; k++) {
                weightsHiddenOutput[j][k] = Math.random() * 2 - 1; // [-1, 1]
            }
        }

        for (int k = 0; k < outputSize; k++) {
            biasOutput[k] = Math.random() * 2 - 1; // [-1, 1]
        }
    }

    public void train(double[][] trainingInputs, double[][] trainingOutputs, int epochs, double learningRate) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int row = 0; row < trainingInputs.length; row++) {
                double[] inputsTraining = trainingInputs[row];
                double[] outputsTraining = trainingOutputs[row];
                double[] hidden = new double[hiddenSize];

                // Implement forward pass (input to hidden)
                for (int weightHiddenIndex = 0; weightHiddenIndex < hiddenSize; weightHiddenIndex++) {
                    double sum = biasHidden[weightHiddenIndex];
                    for (int inputIndex = 0; inputIndex < inputsTraining.length; inputIndex++) {
                        sum += inputsTraining[inputIndex] * weightsInputHidden[inputIndex][weightHiddenIndex];
                    }
                    //sigmoid
                    hidden[weightHiddenIndex] = sigmoid(sum);
                }

                // Implement forward pass (hidden to output)
                double[] outputs = new double[outputSize];
                for (int weightOutputIndex = 0; weightOutputIndex < outputSize; weightOutputIndex++) {
                    double sum = biasOutput[weightOutputIndex];
                    for (int hiddenIndex = 0; hiddenIndex < hiddenSize; hiddenIndex++) {
                        sum += hidden[hiddenIndex] * weightsHiddenOutput[hiddenIndex][weightOutputIndex];
                    }
                    //ya que la salida es lineal aqui no hay sigmoide
                    outputs[weightOutputIndex] = sum;
                }

                // Implement backpropagation

                //error output
                double[] outputErrors = new double[outputSize];
                for (int outputIndex = 0; outputIndex < outputs.length; outputIndex++) {
                    outputErrors[outputIndex] = outputsTraining[outputIndex] - outputs[outputIndex];
                }

                //error hidden
                double[] hiddenErrors = new double[hiddenSize];
                for (int hiddenIndex = 0; hiddenIndex < hidden.length; hiddenIndex++) {
                    double errorSum = 0.0;
                    for (int outputIndex = 0; outputIndex < outputSize; outputIndex++) {
                        errorSum += outputErrors[outputIndex] * weightsHiddenOutput[hiddenIndex][outputIndex];
                    }
                    hiddenErrors[hiddenIndex] = errorSum * sigmoidDerivative(hidden[hiddenIndex]);
                }

                // Implement weight updates

                // Update weights for hidden to output
                for (int hiddenIndex = 0; hiddenIndex < hiddenSize; hiddenIndex++) {
                    for (int outputIndex = 0; outputIndex < outputSize; outputIndex++) {
                        weightsHiddenOutput[hiddenIndex][outputIndex] += learningRate * outputErrors[outputIndex] * hidden[hiddenIndex];
                    }
                }

                // Update weights for input to hidden
                for (int inputIndex = 0; inputIndex < inputSize; inputIndex++) {
                    for (int hiddenIndex = 0; hiddenIndex < hiddenSize; hiddenIndex++) {
                        weightsInputHidden[inputIndex][hiddenIndex] += learningRate * hiddenErrors[hiddenIndex] * inputsTraining[inputIndex];
                    }
                }

                // update BIAS
                for (int outputIndex = 0; outputIndex < outputSize; outputIndex++) {
                    biasOutput[outputIndex] += learningRate * outputErrors[outputIndex];
                }

                for (int hiddenIndex = 0; hiddenIndex < hiddenSize; hiddenIndex++) {
                    biasHidden[hiddenIndex] += learningRate * hiddenErrors[hiddenIndex];
                }

            }
        }
    }

    public double[] predict(double[] inputs) {
        double[] hidden = new double[hiddenSize];
        double[] outputs = new double[outputSize];

        // Forward pass to hidden
        for (int j = 0; j < hiddenSize; j++) {
            double sum = biasHidden[j];
            for (int i = 0; i < inputSize; i++) {
                sum += inputs[i] * weightsInputHidden[i][j];
            }
            hidden[j] = sigmoid(sum);
        }

        // forward pass to output (lineal)
        for (int k = 0; k < outputSize; k++) {
            double sum = biasOutput[k];
            for (int j = 0; j < hiddenSize; j++) {
                sum += hidden[j] * weightsHiddenOutput[j][k];
            }
            outputs[k] = sum;
        }

        return outputs;
    }

    private static double sigmoidDerivative(double hidden) {
        return hidden * (1 - hidden);
    }

    private static double sigmoid(double sum) {
        return 1.0 / (1.0 + Math.exp(-sum));
    }

    public void printModel() {
        System.out.println("weightsInputHidden:");
        for (int i = 0; i < weightsInputHidden.length; i++) {
            for (int j = 0; j < weightsInputHidden[i].length; j++) {
                System.out.printf("weightsInputHidden[%d][%d] = %.10f%n", i, j, weightsInputHidden[i][j]);
            }
        }

        System.out.println("\nbiasHidden:");
        for (int i = 0; i < biasHidden.length; i++) {
            System.out.printf("biasHidden[%d] = %.10f%n", i, biasHidden[i]);
        }

        System.out.println("\nweightsHiddenOutput:");
        for (int i = 0; i < weightsHiddenOutput.length; i++) {
            for (int j = 0; j < weightsHiddenOutput[i].length; j++) {
                System.out.printf("weightsHiddenOutput[%d][%d] = %.10f%n", i, j, weightsHiddenOutput[i][j]);
            }
        }

        System.out.println("\nbiasOutput:");
        for (int i = 0; i < biasOutput.length; i++) {
            System.out.printf("biasOutput[%d] = %.10f%n", i, biasOutput[i]);
        }
    }

}
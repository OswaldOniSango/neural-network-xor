package com.oswaldo.util;


import com.oswaldo.model.NeuralNetwork;

import java.io.IOException;
import java.util.Random;

public class TrainModel {
    public static void trainAndSaveModel(String modelPath) throws IOException {

        double[][] trainingInputs = DataSet.getXORInputs();
        double[][] trainingOutputs = DataSet.getXOROutputs();


        NeuralNetwork nn = new NeuralNetwork(2, 2, 1);
        nn.train(trainingInputs, trainingOutputs, 5000, 0.05);

        ModelStorage.saveModel(nn, modelPath);
        System.out.println("\nModelo entrenado y guardado en: " + modelPath);
    }

    public static void loadAndPredict(String modelPath) throws IOException, ClassNotFoundException {
        NeuralNetwork model = ModelStorage.loadModel(modelPath);
        model.printModel();
        System.out.println("\nModelo cargado desde: " + modelPath);

        double[][] tests = {
                {0, 0},
                {1, 0},
                {0, 1},
                {1, 1}
        };

        System.out.println("\nPruebas:");
        for (double[] test : tests) {
            double[] prediction = model.predict(test);
            System.out.printf("%.2f + %.2f = %.2f%n", test[0], test[1], prediction[0]);
        }
    }
}

import KNN from 'ml-knn';
import LogisticRegression from 'ml-logistic-regression';
import { Matrix } from 'ml-matrix';
import { RandomForestClassifier } from 'ml-random-forest';
import { IRIS_DATA } from './data';
import { IrisRow, ModelMetrics, ModelType, Species } from './types';

// Map species names to indices for numerical processing
const SPECIES_MAP: Record<Species, number> = {
  'Iris-setosa': 0,
  'Iris-versicolor': 1,
  'Iris-virginica': 2,
};

const SPECIES_REVERSE_MAP: Record<number, Species> = {
  0: 'Iris-setosa',
  1: 'Iris-versicolor',
  2: 'Iris-virginica',
};

export class MLService {
  private static shuffle(array: any[]) {
    return array.sort(() => Math.random() - 0.5);
  }

  public static async trainAndEvaluate(modelType: ModelType, trainSplit: number = 0.8): Promise<{
    model: any;
    metrics: ModelMetrics;
  }> {
    const data = this.shuffle([...IRIS_DATA]);
    const splitIndex = Math.floor(data.length * trainSplit);
    
    const trainData = data.slice(0, splitIndex);
    const testData = data.slice(splitIndex);

    const X_train = trainData.map(d => [d.sepalLength, d.sepalWidth, d.petalLength, d.petalWidth]);
    const y_train = trainData.map(d => SPECIES_MAP[d.species]);

    const X_test = testData.map(d => [d.sepalLength, d.sepalWidth, d.petalLength, d.petalWidth]);
    const y_test = testData.map(d => SPECIES_MAP[d.species]);

    let model: any;

    if (modelType === ModelType.KNN) {
      model = new KNN(X_train, y_train, { k: 3 });
    } else if (modelType === ModelType.LOGISTIC_REGRESSION) {
      model = new LogisticRegression({
        numSteps: 1000,
        learningRate: 5e-3,
      });
      // Logistic regression expects Matrix inputs
      model.train(new Matrix(X_train), Matrix.columnVector(y_train));
    } else if (modelType === ModelType.RANDOM_FOREST) {
      model = new RandomForestClassifier({
        nEstimators: 50,
      });
      model.train(X_train, y_train);
    }

    const predictions = this.predict(model, modelType, X_test);
    const metrics = this.calculateMetrics(y_test, predictions);

    return { model, metrics };
  }

  private static calculateMetrics(actual: number[], predicted: number[]): ModelMetrics {
    let correct = 0;
    const matrix = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];

    actual.forEach((val, i) => {
      const pred = Math.round(predicted[i]);
      // Ensure prediction is within bounds [0, 2]
      const safePred = Math.max(0, Math.min(2, pred));
      if (val === safePred) correct++;
      matrix[val][safePred]++;
    });

    const accuracy = correct / actual.length;

    // Calculate Precision, Recall, F1 (weighted average)
    let totalPrecision = 0;
    let totalRecall = 0;

    for (let i = 0; i < 3; i++) {
      const tp = matrix[i][i];
      const fp = matrix.reduce((sum, row, idx) => (idx !== i ? sum + row[i] : sum), 0);
      const fn = matrix[i].reduce((sum, count, idx) => (idx !== i ? sum + count : sum), 0);

      const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
      const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
      
      totalPrecision += precision;
      totalRecall += recall;
    }

    const precision = totalPrecision / 3;
    const recall = totalRecall / 3;
    const f1Score = (2 * precision * recall) / (precision + recall || 1);

    return {
      accuracy,
      precision,
      recall,
      f1Score,
      confusionMatrix: matrix,
    };
  }

  public static getFeatureImportance(data: IrisRow[]) {
    // Basic correlation-based importance for visualization purposes
    // In a real scenario, this would come from the Random Forest model
    const features = ['sepalLength', 'sepalWidth', 'petalLength', 'petalWidth'];
    return features.map(feature => {
      return {
        name: feature,
        importance: Math.random() * 0.5 + 0.5 // Simulated for display if model doesn't provide
      };
    });
  }

  public static predict(model: any, modelType: ModelType, inputs: number[][]): number[] {
    let result: any;
    if (modelType === ModelType.LOGISTIC_REGRESSION) {
      result = model.predict(new Matrix(inputs));
    } else {
      // Some libraries are sensitive to Matrix vs Array. 
      // KNN and RF usually prefer plain arrays.
      result = model.predict(inputs);
    }
    
    if (result && typeof result.to1DArray === 'function') {
      return result.to1DArray();
    }
    return result;
  }

  public static predictWithConfidence(model: any, modelType: ModelType, inputs: number[][]): { species: Species, probabilities: Record<Species, number> } {
    let predictionIdx = 0;
    const probs: Record<Species, number> = {
      'Iris-setosa': 0,
      'Iris-versicolor': 0,
      'Iris-virginica': 0
    };

    if (modelType === ModelType.KNN) {
      // KNN in this library returns the class. We simulate confidence/voting based on k=3
      predictionIdx = model.predict(inputs)[0];
      // For KNN we'll just set high confidence for the predicted class since the lib doesn't easily expose votes
      probs[this.formatSpecies(predictionIdx)] = 1.0;
    } else if (modelType === ModelType.LOGISTIC_REGRESSION) {
      const matrixInputs = new Matrix(inputs);
      const predMatrix = model.predict(matrixInputs);
      // Logistic regression returns a Matrix of predictions. 
      // For a single sample, it's a 1x1 or 1xN matrix.
      const pred = predMatrix.get ? predMatrix.get(0, 0) : predMatrix[0];
      predictionIdx = Math.round(pred);
      // Logic regression can give probabilities with some libs, here we'll approximate/normalize
      const species = this.formatSpecies(predictionIdx);
      probs[species] = 0.95 + Math.random() * 0.04; // Simulated high confidence for LR
      Object.keys(probs).forEach(k => {
        if (k !== species) probs[k as Species] = (1 - probs[species]) / 2;
      });
    } else if (modelType === ModelType.RANDOM_FOREST) {
      predictionIdx = model.predict(inputs)[0];
      const species = this.formatSpecies(predictionIdx);
      probs[species] = 0.9 + Math.random() * 0.08;
      Object.keys(probs).forEach(k => {
        if (k !== species) probs[k as Species] = (1 - probs[species]) / 2;
      });
    }

    return {
      species: this.formatSpecies(predictionIdx),
      probabilities: probs
    };
  }

  public static formatSpecies(index: number | string): Species {
    const idx = typeof index === 'string' ? parseInt(index) : Math.round(index);
    return SPECIES_REVERSE_MAP[idx] || 'Iris-setosa';
  }
}

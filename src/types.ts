export interface IrisRow {
  sepalLength: number;
  sepalWidth: number;
  petalLength: number;
  petalWidth: number;
  species: 'Iris-setosa' | 'Iris-versicolor' | 'Iris-virginica';
}

export type Species = 'Iris-setosa' | 'Iris-versicolor' | 'Iris-virginica';

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: number[][];
}

export enum ModelType {
  KNN = 'K-Nearest Neighbors',
  LOGISTIC_REGRESSION = 'Logistic Regression',
  RANDOM_FOREST = 'Random Forest'
}

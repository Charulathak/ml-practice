<?php
require __DIR__ . '/vendor/autoload.php';

use Rubix\ML\Datasets\Labeled;
use Rubix\ML\Datasets\Unlabeled;
use Rubix\ML\Classifiers\LogisticRegression;
use Rubix\ML\NeuralNet\Optimizers\Adam;
use Rubix\ML\CrossValidation\Metrics\Accuracy;

use Rubix\ML\NeuralNet\CostFunctions\BinaryCrossEntropy;
use Rubix\ML\CrossValidation\Metrics\MCC;

$samples = [[35, 2], [45, 2], [50, 3], [55, 3], [60, 4], [70, 3], [80, 5], [40, 4], [65, 2], [90, 5]];
$labels = ['Fail', 'Fail', 'Fail', 'Pass', 'Pass', 'Pass', 'Pass', 'Fail', 'Fail', 'Pass'];

$dataset = new Labeled($samples, $labels);
[$training, $testing] = $dataset->stratifiedSplit(0.75); 

$model = new LogisticRegression();
$model->train($training);

$predictions = $model->predict($testing);

$estimate = $model->predict(new UnLabeled([[66, 9]]));
print_r($testing);
print_r($predictions);
print_r($estimate);
echo (new Accuracy())->score($predictions, $testing->labels());

?>
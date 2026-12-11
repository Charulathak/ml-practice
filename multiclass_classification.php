<?php
require __DIR__ . '/vendor/autoload.php';

use Rubix\ML\Datasets\Labeled;
use Rubix\ML\Datasets\Unlabeled;
use Rubix\ML\Classifiers\KNearestNeighbors;
use Rubix\ML\Kernels\Distance\Manhattan;
use Rubix\ML\CrossValidation\Metrics\Accuracy;
use Rubix\ML\CrossValidation\Metrics\RMSE;
use Rubix\ML\CrossValidation\Metrics\MeanAbsoluteError;

use Rubix\ML\Pipeline;
use Rubix\ML\Transformers\ZScaleStandardizer;


$samples = [[45, 0], [40, 1], [38, 1], [30, 2], [28, 3], [32, 2], [15, 6], [12, 7], [18, 5], [25, 3]];
$labels = ['High', 'High', 'High', 'Medium', 'Medium', 'Medium', 'Low', 'Low', 'Low', 'Medium'];

$dataset = new Labeled($samples, $labels);

$estimator = new Pipeline([new ZScaleStandardizer(true)], new KNearestNeighbors(3, false, new Manhattan()));
//$estimator = new KNearestNeighbors(3, false, new Manhattan());
[$training, $testing] = $dataset->randomize()->split(0.7);

$estimator->train($training);

$predictions = $estimator->predict(new UnLabeled([[35, 2]]));

print_r($testing);
print_r($predictions);
//echo "Accuracy : " . abs((new Accuracy())->score($predictions, $testing->labels())) . PHP_EOL;


?>
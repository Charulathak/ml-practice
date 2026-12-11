<?php
require __DIR__ . '/vendor/autoload.php';

use Rubix\ML\Extractors\CSV;
use Rubix\ML\Extractors\ColumnPicker;
use Rubix\ML\Datasets\Labeled;
use Rubix\ML\Datasets\Unlabeled;
use Rubix\ML\Pipeline;
use Rubix\ML\Transformers\ZScaleStandardizer;
use Rubix\ML\Regressors\Adaline;
use Rubix\ML\NeuralNet\Optimizers\Adam;
use Rubix\ML\CrossValidation\Metrics\Accuracy;
use Rubix\ML\CrossValidation\Metrics\RMSE;
use Rubix\ML\CrossValidation\Metrics\MeanAbsoluteError;

$extractor = new ColumnPicker(new CSV('chicago_taxi_train.csv', true), ['TRIP_MILES','FARE']);
if(empty($extractor)) die("Something Failed!"); 

$samples=$labels=[];
foreach($extractor as $row){
	if($row['TRIP_MILES'] !== '' && $row['FARE'] !== ''){
		$samples[] = [(float)$row['TRIP_MILES']];
		$labels[] = (float)$row['FARE'];
	}
}

$dataset = new Labeled($samples, $labels);
echo "---- CSV File Loaded ---- \n";
echo "Total Records: ". $dataset->numSamples() . PHP_EOL;

echo "Correlation Miles vs Fare: " . round(correlation(array_column($samples, 0), $labels), 3) . PHP_EOL;
//echo "Correlation Minutes vs Fare: " . round(correlation(array_column($samples, 1), $labels), 3) . PHP_EOL;

$model = new Pipeline([new ZScaleStandardizer()], new Adaline(512, new Adam(0.1), 1.e-4, 500));
[$training, $testing] = $dataset->randomize()->split(0.8);

$model->train($training);

$predictions = $model->predict($testing);
$losses = $model->losses();
$mean = array_sum($labels) / count($labels);
$var  = array_sum(array_map(fn($f) => ($f - $mean) ** 2, $labels)) / count($labels);
echo "Baseline RMSE: " . round(sqrt($var), 2) . PHP_EOL;
echo "RMSE : " . abs((new RMSE())->score($predictions, $testing->labels())) . PHP_EOL;
echo "MAE : " . abs((new MeanAbsoluteError())->score($predictions, $testing->labels())) . PHP_EOL;
echo "Losses: ". print_r($losses, 1) . PHP_EOL;

function correlation(array $a, array $b): float {
    $n = count($a);
    $ma = array_sum($a) / $n;
    $mb = array_sum($b) / $n;
    $num = $da = $db = 0.0;
    for ($i = 0; $i < $n; $i++) {
        $num += ($a[$i] - $ma) * ($b[$i] - $mb);
        $da  += ($a[$i] - $ma) ** 2;
        $db  += ($b[$i] - $mb) ** 2;
    }
    return $num / sqrt($da * $db);
}
?>
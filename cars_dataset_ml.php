<?php
require __DIR__ . '/vendor/autoload.php';

use Rubix\ML\Datasets\Labeled;
use Rubix\ML\Datasets\Unlabeled;
use Rubix\ML\Regressors\Ridge;
use Rubix\ML\Pipeline;
use Rubix\ML\Transformers\ZScaleStandardizer;
use Rubix\ML\Classifiers\KNearestNeighbors;
use Rubix\ML\Kernels\Distance\Manhattan;
use Rubix\ML\CrossValidation\Reports\MulticlassBreakdown;
use Rubix\ML\CrossValidation\Reports\ConfusionMatrix;
use Rubix\ML\CrossValidation\Metrics\Accuracy;
use Rubix\ML\CrossValidation\Metrics\MeanAbsoluteError;
use Rubix\ML\CrossValidation\Metrics\RMSE;
use Rubix\ML\CrossValidation\Metrics\RSquared;

$rows = json_decode(file_get_contents('carsData.json'), true);
echo "Total No of Records: " . count($rows) . PHP_EOL;

$miles_per_gallon_null = $horsepower_null = 0;
$samples = $labels = $origin_rows = $samples1 = $samples2 = [];
foreach($rows as $row){
	if($row['Miles_per_Gallon'] === null || $row['Miles_per_Gallon'] === '') $miles_per_gallon_null += 1; 
	if($row['Horsepower'] === null || $row['Horsepower'] === '') $horsepower_null += 1;
	
	if($row['Miles_per_Gallon'] !== null){
		$origin_rows[$row['Origin']][]=$row['Miles_per_Gallon'];
		$years_rows[date("Y", strtotime($row['Year']))][]=$row['Miles_per_Gallon'];
	}
}

$cleaned_rows = array_values(array_filter($rows, function($v){ if($v['Miles_per_Gallon'] !== null && $v['Horsepower'] !== null) return $v; }));
foreach($cleaned_rows as $row){
	$samples[] = [(float)$row['Horsepower'], (float)$row['Weight_in_lbs']];
	$samples1[] = [(float)$row['Horsepower']];
	
	$samples2[] = [(float)$row['Horsepower'], (float)$row['Cylinders'], (float)$row['Weight_in_lbs'], (float)$row['Displacement']];
	$labels[] = $row['Miles_per_Gallon'];
	$labels2[] = $row['Origin'];

}

echo "Total rows having Miles per Gallon null: " . $miles_per_gallon_null . PHP_EOL;
echo "Total rows having Horsepower null: " . $horsepower_null . PHP_EOL;
echo "Total rows after cleaned: " . count($cleaned_rows) . PHP_EOL;

$maxHorsePower = max(array_column($cleaned_rows, 'Horsepower'));
$maxHPId = array_search($maxHorsePower, array_column($cleaned_rows, 'Horsepower'));

echo "Car with maximum Horsepower: " . $cleaned_rows[$maxHPId]['Name'] . ' - ' . $maxHorsePower . PHP_EOL;

$maxMilePerGllon = max(array_column($cleaned_rows, 'Miles_per_Gallon'));
$maxMilePerGllonId = array_search($maxMilePerGllon, array_column($cleaned_rows, 'Miles_per_Gallon'));

echo "Car with maximum Miles per gallon: " . $cleaned_rows[$maxMilePerGllonId]['Name'] . ' - ' . $maxMilePerGllon . PHP_EOL;

echo "Average Miles per gallon for each origin: " . PHP_EOL;
$origin_avg_arr = array_map(function($v){
	return round((array_sum($v) / count($v)), 2);
}, $origin_rows);
print_r($origin_avg_arr);

echo "Most Fuel Efficient Origin: " . array_search(max($origin_avg_arr), $origin_avg_arr) . PHP_EOL;

echo "Cars count for each cyclinders: " . PHP_EOL;
$counts = array_count_values(array_column($rows, 'Cylinders'));
ksort($counts); 
print_r($counts);
$mile_per_gallon_arr = array_column($cleaned_rows, 'Miles_per_Gallon');
echo "Correlation Miles_per_gallon VS Horsepower: " . round(correlation($mile_per_gallon_arr, array_column($cleaned_rows, 'Horsepower')), 2) . PHP_EOL;
echo "Correlation Miles_per_gallon VS Weight_in_lbs: " . round(correlation($mile_per_gallon_arr, array_column($cleaned_rows, 'Weight_in_lbs')), 2) . PHP_EOL;
echo "Correlation Miles_per_gallon VS Displacement: " . round(correlation($mile_per_gallon_arr, array_column($cleaned_rows, 'Displacement')), 2) . PHP_EOL;
echo "Weight_in_lbs has strongest relationship. It has strong negative correlation. If Weight_in_lbs decrease, Miles per gallon increases";

echo "Average MPG for years: " . PHP_EOL;
$years_avg_arr = array_map(function($v){
	return round((array_sum($v) / count($v)), 2);
}, $years_rows);
print_r($years_avg_arr);

echo "The MPG values goes UP and DOWN for previous years comparison but overall it has increased" . PHP_EOL;
echo "Average MPG for the year 1970: " . $years_avg_arr['1970'] . PHP_EOL;
echo "Average MPG for the year 1982: " . $years_avg_arr['1982'] . PHP_EOL;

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
// ----------------------------PART C---------------------------------

function model($smple, $labels, $flag=0){
	$dataset = new Labeled($smple, $labels);
	mt_srand(42);
	$estimator = new Pipeline([new ZScaleStandardizer()],new Ridge());
	[$training, $testing] = $dataset->randomize()->split(0.8);
	$estimator->train($training);

	$predictions = $estimator->predict($testing);

	$mean = array_sum($labels) / count($labels);
	$var  = array_sum(array_map(fn($f) => ($f - $mean) ** 2, $labels)) / count($labels);
	echo "Baseline RMSE: " . round(sqrt($var), 2) . PHP_EOL;

	echo "MAE: " . abs(round((new MeanAbsoluteError())->score($predictions, $testing->labels()), 2)) . PHP_EOL;
	echo "RMSE: " . abs(round((new RMSE())->score($predictions, $testing->labels()), 2)) . PHP_EOL;
	echo "RSquared: " . round((new RSquared())->score($predictions, $testing->labels()), 2) . PHP_EOL;
	
	if($flag){
		$new_prediction = $estimator->predict(new Unlabeled([[130, 3500]]));
		echo "MPG for a car with 130 horsepower and weight 3500 lbs:" . round($new_prediction[0], 2) . PHP_EOL;
		return array($testing, $predictions);
	}
}

echo "Model with one feature (Horsepower):" . PHP_EOL;
model($samples1, $labels);

echo "Model with two features (Horsepower, Weight_in_lbs):" . PHP_EOL;
[$testing, $predictions] = model($samples, $labels, 1);

$actual = $testing->labels();
$samples = $testing->samples();

$rowsOut = [];
foreach($samples as $i => $s){
	$rowsOut[] = [
		"hp" => $s[0],
		"actual" => $actual[$i],
		"predicted" => $predictions[$i],
		"error" => round(($predictions[$i]-$actual[$i]), 2)
	];
}
usort($rowsOut, fn($a, $b) => $a['hp'] <=> $b['hp']);

$n = count($rowsOut);
$third = intdiv($n, 3);

$zones = [
    'LOW hp'  => array_slice($rowsOut, 0, $third),
    'MID hp'  => array_slice($rowsOut, $third, $third),
    'HIGH hp' => array_slice($rowsOut, 2 * $third),
];

foreach ($zones as $name => $zone) {
    $avg = array_sum(array_column($zone, 'error')) / count($zone);
    echo "$name: average error = " . round($avg, 2) . PHP_EOL;
}

//--------------------PART E ----------------------------------
$testLabels = [];
foreach($cleaned_rows as $c_row){
	
	if($c_row["Miles_per_Gallon"] >= 25){
		$testLabels[] = 'Efficient';
	}else{
		$testLabels[] = 'Thirsty';
	}
}
$dataset1 = new Labeled($samples2, $testLabels);

echo "Class counts: " . PHP_EOL;
print_r(array_count_values($testLabels));
$estimator1 = new Pipeline([new ZScaleStandardizer()],new KNearestNeighbors(5, false, new Manhattan()));
mt_srand(42);
[$training1, $testing1] = $dataset1->randomize()->stratifiedSplit(0.8);
$estimator1->train($training1);
$class_predictions = $estimator1->predict($testing1);

echo "Accuracy: " . (new Accuracy())->score($class_predictions, $testing1->labels()) . PHP_EOL;
$report = new MulticlassBreakdown();
$results = $report->generate($class_predictions, $testing1->labels());
print_r($results['classes']['Efficient']);


$dataset2 = new Labeled($samples2, $labels2);

$estimator2 = new Pipeline([new ZScaleStandardizer()],new KNearestNeighbors(5, false, new Manhattan()));
mt_srand(42);
[$training2, $testing2] = $dataset2->randomize()->stratifiedSplit(0.8);

$estimator2->train($training2);
$origin_predictions = $estimator2->predict($testing2);

print_r((new ConfusionMatrix())->generate($origin_predictions, $testing2->labels()));

// Q18: scaling comparison, averaged over 5 seeds
function knnAccuracy(array $samples, array $labels, bool $scale, int $seed): float
{
    mt_srand($seed);
    [$train, $test] = (new Labeled($samples, $labels))->randomize()->stratifiedSplit(0.8);
    $model = new Pipeline(
        $scale ? [new ZScaleStandardizer()] : [],
        new KNearestNeighbors(5, false, new Manhattan())
    );
    $model->train($train);
    return (new Accuracy())->score($model->predict($test), $test->labels());
}

foreach ([false, true] as $scale) {
    $sum = 0;
    foreach ([1, 2, 3, 4, 5] as $seed) {
        $sum += knnAccuracy($samples2, $testLabels, $scale, $seed);
    }
    echo ($scale ? 'With scaling:    ' : 'Without scaling: ') . round($sum / 5, 3) . PHP_EOL;
}

echo "Origin:Europe is predicted worst";
?>
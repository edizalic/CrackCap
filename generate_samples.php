<?php

declare(strict_types=1);

/**
 * Aligned CAPTCHA-like dataset generator.
 *
 * This version matches your validation samples better:
 * - 215x80 image
 * - centered/aligned 4-character text
 * - small whole-word rotation only
 * - gray bold text
 * - noise dots
 * - light gray curves
 *
 * Usage:
 *   php generate_samples.php --count=5000 --out=dataset --font="C:\Windows\Fonts\arialbd.ttf"
 */

$options = getopt('', [
    'count::',
    'out::',
    'font::',
    'width::',
    'height::',
    'chars::',
    'seed::',
]);

$count  = isset($options['count']) ? (int)$options['count'] : 1000;
$outDir = $options['out'] ?? __DIR__ . DIRECTORY_SEPARATOR . 'dataset';
$width  = isset($options['width']) ? (int)$options['width'] : 215;
$height = isset($options['height']) ? (int)$options['height'] : 80;
$length = isset($options['chars']) ? (int)$options['chars'] : 4;

if (isset($options['seed'])) {
    mt_srand((int)$options['seed']);
}

/**
 * Adjust this if your validation set excludes confusing chars.
 *
 * Current:
 * A-Z, a-z, 0-9
 */
$charset = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';

$fontPath = $options['font'] ?? findFontPath();

if (!$fontPath || !file_exists($fontPath)) {
    fwrite(STDERR, "Font not found.\n");
    fwrite(STDERR, "Pass one manually, for example:\n");
    fwrite(STDERR, "  php generate_samples.php --font=\"C:\\Windows\\Fonts\\arialbd.ttf\"\n");
    exit(1);
}

$imagesDir = $outDir . DIRECTORY_SEPARATOR . 'images';

if (!is_dir($imagesDir) && !mkdir($imagesDir, 0777, true) && !is_dir($imagesDir)) {
    throw new RuntimeException("Failed to create output directory: {$imagesDir}");
}

$labelsPath = $outDir . DIRECTORY_SEPARATOR . 'labels.csv';
$labelsFp = fopen($labelsPath, 'w');

if ($labelsFp === false) {
    throw new RuntimeException("Failed to open labels file: {$labelsPath}");
}

fputcsv($labelsFp, ['filename', 'label'], ',', '"', '\\');

for ($i = 1; $i <= $count; $i++) {
    $text = randomString($length, $charset);

    $img = imagecreatetruecolor($width, $height);

    if ($img === false) {
        throw new RuntimeException('Failed to create image.');
    }

    imagealphablending($img, true);
    imagesavealpha($img, false);

    // White / almost-white background
    $bg = imagecolorallocate($img, 255, 255, 255);
    imagefilledrectangle($img, 0, 0, $width, $height, $bg);

    if (mt_rand(0, 100) < 20) {
        $shade = mt_rand(249, 254);
        $bg2 = imagecolorallocate($img, $shade, $shade, $shade);
        imagefilledrectangle($img, 0, 0, $width, $height, $bg2);
    }

    // Background curves
    $backgroundCurveCount = mt_rand(1, 2);
    for ($c = 0; $c < $backgroundCurveCount; $c++) {
        drawCurve($img, $width, $height, true);
    }

    // Noise before text
    drawSpeckleNoise($img, $width, $height, mt_rand(220, 430));

    // Aligned text
    drawCaptchaText($img, $text, $fontPath, $width, $height);

    // Optional foreground curve
    $foregroundCurveCount = mt_rand(0, 1);
    for ($c = 0; $c < $foregroundCurveCount; $c++) {
        drawCurve($img, $width, $height, false);
    }

    // Noise after text
    drawSpeckleNoise($img, $width, $height, mt_rand(120, 260));

    // Very rare blur only
    if (mt_rand(0, 100) < 5) {
        @imagefilter($img, IMG_FILTER_SELECTIVE_BLUR);
    }

    $filename = sprintf('%06d_%s.png', $i, $text);
    $fullPath = $imagesDir . DIRECTORY_SEPARATOR . $filename;

    imagepng($img, $fullPath);
    imagedestroy($img);

    fputcsv($labelsFp, [$filename, $text], ',', '"', '\\');

    if ($i % 100 === 0) {
        echo "Generated {$i} / {$count}\n";
    }
}

fclose($labelsFp);

echo "Done.\n";
echo "Images: {$imagesDir}\n";
echo "Labels: {$labelsPath}\n";


/* ---------------------------- Helper functions ---------------------------- */

function findFontPath(): ?string
{
    $candidates = [
        // Windows
        'C:\\Windows\\Fonts\\arialbd.ttf',
        'C:\\Windows\\Fonts\\Arialbd.ttf',
        'C:\\Windows\\Fonts\\ARIALBD.TTF',
        'C:\\Windows\\Fonts\\verdanab.ttf',
        'C:\\Windows\\Fonts\\Verdana.ttf',
        'C:\\Windows\\Fonts\\tahomabd.ttf',
        'C:\\Windows\\Fonts\\tahoma.ttf',

        // Linux
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',
        '/usr/share/fonts/truetype/freefont/FreeSansBold.ttf',

        // macOS
        '/Library/Fonts/Arial Bold.ttf',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    ];

    foreach ($candidates as $path) {
        if (file_exists($path)) {
            return $path;
        }
    }

    return null;
}

function randomString(int $length, string $charset): string
{
    $result = '';
    $max = strlen($charset) - 1;

    for ($i = 0; $i < $length; $i++) {
        $result .= $charset[mt_rand(0, $max)];
    }

    return $result;
}

function drawSpeckleNoise($img, int $width, int $height, int $count): void
{
    for ($i = 0; $i < $count; $i++) {
        $x = mt_rand(0, $width - 1);
        $y = mt_rand(0, $height - 1);

        $g = mt_rand(70, 165);
        $color = imagecolorallocate($img, $g, $g, $g);

        imagesetpixel($img, $x, $y, $color);

        // Very small clusters
        if (mt_rand(0, 100) < 6) {
            $x2 = max(0, min($width - 1, $x + mt_rand(-1, 1)));
            $y2 = max(0, min($height - 1, $y + mt_rand(-1, 1)));
            imagesetpixel($img, $x2, $y2, $color);
        }
    }
}

function drawCaptchaText($img, string $text, string $fontPath, int $width, int $height): void
{
    /*
     * Important:
     * Your real validation images have aligned text.
     * So we draw the whole string at once instead of rotating each character separately.
     */

    $fontSize = mt_rand(31, 36);
    $angle = mt_rand(-4, 4);

    $g = mt_rand(95, 125);
    $textColor = imagecolorallocate($img, $g, $g, $g);

    $bbox = imagettfbbox($fontSize, $angle, $fontPath, $text);

    if ($bbox === false) {
        return;
    }

    $minX = min($bbox[0], $bbox[2], $bbox[4], $bbox[6]);
    $maxX = max($bbox[0], $bbox[2], $bbox[4], $bbox[6]);
    $minY = min($bbox[1], $bbox[3], $bbox[5], $bbox[7]);
    $maxY = max($bbox[1], $bbox[3], $bbox[5], $bbox[7]);

    $textWidth = $maxX - $minX;
    $textHeight = $maxY - $minY;

    // Center text like the validation images
    $x = (int)(($width - $textWidth) / 2) - $minX + mt_rand(-5, 5);
    $y = (int)(($height - $textHeight) / 2) - $minY + mt_rand(-2, 3);

    imagettftext($img, $fontSize, $angle, $x, $y, $textColor, $fontPath, $text);

    // Slight bold effect
    if (mt_rand(0, 100) < 45) {
        imagettftext($img, $fontSize, $angle, $x + 1, $y, $textColor, $fontPath, $text);
    }

    // Sometimes thicken downward by 1px, but not always
    if (mt_rand(0, 100) < 20) {
        imagettftext($img, $fontSize, $angle, $x, $y + 1, $textColor, $fontPath, $text);
    }
}

function drawCurve($img, int $width, int $height, bool $background = true): void
{
    /*
     * Validation samples have thin, soft gray curves.
     * Keep curves but don't make them dominate the text.
     */

    $numPoints = mt_rand(4, 6);
    $points = [];

    for ($i = 0; $i < $numPoints; $i++) {
        $x = (int)round(($i / max(1, $numPoints - 1)) * $width) + mt_rand(-25, 25);
        $y = mt_rand(-10, $height + 10);
        $points[] = [$x, $y];
    }

    if (mt_rand(0, 100) < 65) {
        $points[0][0] = mt_rand(-50, -5);
    }

    if (mt_rand(0, 100) < 65) {
        $points[$numPoints - 1][0] = mt_rand($width + 5, $width + 50);
    }

    if ($background) {
        $g = mt_rand(175, 205);
        $thickness = mt_rand(1, 2);
    } else {
        $g = mt_rand(155, 190);
        $thickness = mt_rand(1, 2);
    }

    $color = imagecolorallocate($img, $g, $g, $g);

    imagesetthickness($img, $thickness);

    $curve = catmullRomSpline($points, 18);

    for ($i = 0, $len = count($curve) - 1; $i < $len; $i++) {
        imageline(
            $img,
            (int)round($curve[$i][0]),
            (int)round($curve[$i][1]),
            (int)round($curve[$i + 1][0]),
            (int)round($curve[$i + 1][1]),
            $color
        );
    }

    imagesetthickness($img, 1);
}

function catmullRomSpline(array $points, int $segmentsPerPair = 16): array
{
    $result = [];

    if (count($points) < 2) {
        return $points;
    }

    $extended = [];
    $extended[] = $points[0];

    foreach ($points as $p) {
        $extended[] = $p;
    }

    $extended[] = $points[count($points) - 1];

    for ($i = 0; $i < count($extended) - 3; $i++) {
        $p0 = $extended[$i];
        $p1 = $extended[$i + 1];
        $p2 = $extended[$i + 2];
        $p3 = $extended[$i + 3];

        for ($j = 0; $j < $segmentsPerPair; $j++) {
            $t = $j / $segmentsPerPair;
            $tt = $t * $t;
            $ttt = $tt * $t;

            $x = 0.5 * (
                    (2 * $p1[0]) +
                    (-$p0[0] + $p2[0]) * $t +
                    (2 * $p0[0] - 5 * $p1[0] + 4 * $p2[0] - $p3[0]) * $tt +
                    (-$p0[0] + 3 * $p1[0] - 3 * $p2[0] + $p3[0]) * $ttt
                );

            $y = 0.5 * (
                    (2 * $p1[1]) +
                    (-$p0[1] + $p2[1]) * $t +
                    (2 * $p0[1] - 5 * $p1[1] + 4 * $p2[1] - $p3[1]) * $tt +
                    (-$p0[1] + 3 * $p1[1] - 3 * $p2[1] + $p3[1]) * $ttt
                );

            $result[] = [$x, $y];
        }
    }

    $result[] = $points[count($points) - 1];

    return $result;
}
using PureHDF;

using Cavern.Virtualizer;

namespace Cavernize.Logic.Rendering;

/// <summary>
/// Native reader for AES69 SOFA (Spatially Oriented Format for Acoustics) HRIR/BRIR files.
/// </summary>
public static class SOFAImporter {
    /// <summary>
    /// Canonical 16-channel 3D dome matching Cavern's default virtualizer layout (x = elevation, y = azimuth).
    /// </summary>
    static readonly (float X, float Y)[] canonicalDome = [
        (0, 0), (-45, 0),
        (0, -45), (0, 45), (-45, -45), (-45, 45),
        (0, -90), (0, 90), (-45, -90), (-45, 90),
        (0, -135), (0, 135), (-45, -135), (-45, 135),
        (0, 180), (-45, 180)
    ];

    /// <summary>
    /// Load a SOFA file and build a <see cref="VirtualChannel"/> set for <see cref="VirtualizerFilter"/>.
    /// </summary>
    public static (VirtualChannel[] Channels, int SampleRate, float ReferenceDistance) Load(string path, float crossoverFrequency = 120f) {
        using var file = H5File.OpenRead(path);

        double[] srData = ReadAsDoubleArray(file.Dataset("Data.SamplingRate"));
        if (srData.Length == 0 || srData[0] <= 0) {
            throw new InvalidDataException("Invalid or missing Data.SamplingRate in SOFA file.");
        }
        int sampleRate = (int)Math.Round(srData[0]);

        IH5Dataset irDataset = file.Dataset("Data.IR");
        ulong[] irDims = irDataset.Space.Dimensions;
        if (irDims.Length != 3) {
            throw new InvalidDataException($"Expected 3D Data.IR dataset [M, R, N], got {irDims.Length}D.");
        }

        int measurements = (int)irDims[0];
        int receivers = (int)irDims[1];
        int irLength = (int)irDims[2];
        if (measurements == 0 || irLength == 0) {
            throw new InvalidDataException("SOFA Data.IR dataset is empty.");
        }
        if (receivers != 2) {
            throw new NotSupportedException($"Only binaural (2-receiver) SOFA files are supported, got {receivers} receivers.");
        }

        double[] rawIR = ReadAsDoubleArray(irDataset);
        IH5Dataset posDataset = file.Dataset("SourcePosition");
        double[] rawPos = ReadAsDoubleArray(posDataset);
        if (rawPos.Length < measurements * 3) {
            throw new InvalidDataException("SOFA SourcePosition dataset has fewer coordinates than measurements.");
        }

        string posType = ReadStringAttribute(posDataset, "Type") ?? "spherical";
        string posUnits = ReadStringAttribute(posDataset, "Units") ?? "degree, degree, metre";
        bool isCartesian = posType.Contains("cartesian", StringComparison.OrdinalIgnoreCase);
        bool isRadians = !isCartesian && posUnits.Contains("radian", StringComparison.OrdinalIgnoreCase);

        (float x, float y, float r)[] positions = new (float, float, float)[measurements];
        double distanceSum = 0;
        int distanceCount = 0;
        for (int m = 0; m < measurements; m++) {
            double c0 = rawPos[m * 3];
            double c1 = rawPos[m * 3 + 1];
            double c2 = rawPos[m * 3 + 2];

            double azDeg, elDeg, radius;
            if (isCartesian) {
                radius = Math.Sqrt(c0 * c0 + c1 * c1 + c2 * c2);
                azDeg = Math.Atan2(c1, c0) * (180.0 / Math.PI);
                elDeg = radius > 0 ? Math.Asin(Math.Clamp(c2 / radius, -1.0, 1.0)) * (180.0 / Math.PI) : 0;
            } else {
                azDeg = isRadians ? c0 * (180.0 / Math.PI) : c0;
                elDeg = isRadians ? c1 * (180.0 / Math.PI) : c1;
                radius = c2;
            }

            // SOFA spherical: +az = left, +el = up. Cavern: +y = right, -x = up.
            float cavernX = (float)-elDeg;
            float cavernY = NormalizeAzimuth((float)-azDeg);
            positions[m] = (cavernX, cavernY, (float)radius);
            if (radius > 0 && !double.IsNaN(radius) && !double.IsInfinity(radius)) {
                distanceSum += radius;
                distanceCount++;
            }
        }
        float referenceDistance = distanceCount > 0 ? (float)(distanceSum / distanceCount) : 1f;

        double[] rawDelay = TryReadOptionalDoubleArray(file, "Data.Delay");

        List<(int Index, float X, float Y)> selected = SelectMeasurements(positions);

        // Extract left/right IRs and find global peak so ILD across ears and directions is preserved.
        float[][] leftIRs = new float[selected.Count][];
        float[][] rightIRs = new float[selected.Count][];
        int[] leftDelays = new int[selected.Count];
        int[] rightDelays = new int[selected.Count];
        float globalPeak = 0;

        for (int i = 0; i < selected.Count; i++) {
            int m = selected[i].Index;
            int leftOffset = (m * receivers) * irLength;
            int rightOffset = (m * receivers + 1) * irLength;

            float[] left = new float[irLength];
            float[] right = new float[irLength];
            for (int n = 0; n < irLength; n++) {
                float lv = (float)rawIR[leftOffset + n];
                float rv = (float)rawIR[rightOffset + n];
                left[n] = lv;
                right[n] = rv;
                float absL = MathF.Abs(lv);
                float absR = MathF.Abs(rv);
                if (absL > globalPeak) {
                    globalPeak = absL;
                }
                if (absR > globalPeak) {
                    globalPeak = absR;
                }
            }

            leftIRs[i] = TrimTrailingZeros(left);
            rightIRs[i] = TrimTrailingZeros(right);

            if (rawDelay != null) {
                double dL = 0, dR = 0;
                if (rawDelay.Length >= measurements * 2) {
                    dL = rawDelay[m * 2];
                    dR = rawDelay[m * 2 + 1];
                } else if (rawDelay.Length >= 2) {
                    dL = rawDelay[0];
                    dR = rawDelay[1];
                }
                double minDelay = Math.Min(dL, dR);
                leftDelays[i] = (int)Math.Round(Math.Max(0, dL - minDelay));
                rightDelays[i] = (int)Math.Round(Math.Max(0, dR - minDelay));
            }
        }

        if (globalPeak > 0) {
            float scale = 1f / globalPeak;
            for (int i = 0; i < selected.Count; i++) {
                ScaleInPlace(leftIRs[i], scale);
                ScaleInPlace(rightIRs[i], scale);
            }
        }

        VirtualChannel[] channels = new VirtualChannel[selected.Count];
        for (int i = 0; i < selected.Count; i++) {
            channels[i] = new VirtualChannel(selected[i].X, selected[i].Y, leftIRs[i], rightIRs[i],
                leftDelays[i], rightDelays[i], sampleRate, crossoverFrequency);
        }
        return (channels, sampleRate, referenceDistance);
    }

    static List<(int Index, float X, float Y)> SelectMeasurements((float X, float Y, float R)[] positions) {
        List<(int Index, float X, float Y)> result = new();
        if (positions.Length <= 24) {
            for (int m = 0; m < positions.Length; m++) {
                result.Add((m, positions[m].X, positions[m].Y));
            }
            return result;
        }

        (double ux, double uy, double uz)[] unitVectors = new (double, double, double)[positions.Length];
        for (int m = 0; m < positions.Length; m++) {
            unitVectors[m] = ToUnitVector(positions[m].X, positions[m].Y);
        }

        HashSet<int> usedIndices = new();
        foreach ((float targetX, float targetY) in canonicalDome) {
            (double tx, double ty, double tz) = ToUnitVector(targetX, targetY);
            int bestIndex = -1;
            double bestDot = double.NegativeInfinity;

            for (int m = 0; m < positions.Length; m++) {
                double dot = tx * unitVectors[m].ux + ty * unitVectors[m].uy + tz * unitVectors[m].uz;
                if (dot > bestDot) {
                    bestDot = dot;
                    bestIndex = m;
                }
            }

            if (bestIndex < 0 || !usedIndices.Add(bestIndex)) {
                continue;
            }

            // Snap to canonical coordinates if within 2 degrees so VirtualizerFilter.SetLayout recognizes center/front wall.
            double angleDeg = Math.Acos(Math.Clamp(bestDot, -1.0, 1.0)) * (180.0 / Math.PI);
            if (angleDeg <= 2.0) {
                result.Add((bestIndex, targetX, targetY));
            } else {
                result.Add((bestIndex, positions[bestIndex].X, positions[bestIndex].Y));
            }
        }
        return result;
    }

    static (double X, double Y, double Z) ToUnitVector(float cavernX, float cavernY) {
        double el = -cavernX * (Math.PI / 180.0);
        double az = cavernY * (Math.PI / 180.0);
        double cosEl = Math.Cos(el);
        return (cosEl * Math.Sin(az), Math.Sin(el), cosEl * Math.Cos(az));
    }

    static float NormalizeAzimuth(float degrees) {
        degrees %= 360f;
        if (degrees <= -180f) {
            degrees += 360f;
        } else if (degrees > 180f) {
            degrees -= 360f;
        }
        return degrees == -0f ? 0f : degrees;
    }

    static float[] TrimTrailingZeros(float[] samples) {
        int end = samples.Length - 1;
        while (end > 0 && samples[end] == 0) {
            end--;
        }
        if (end + 1 == samples.Length) {
            return samples;
        }
        float[] trimmed = new float[end + 1];
        Array.Copy(samples, trimmed, end + 1);
        return trimmed;
    }

    static void ScaleInPlace(float[] samples, float scale) {
        for (int i = 0; i < samples.Length; i++) {
            samples[i] *= scale;
        }
    }

    static double[] ReadAsDoubleArray(IH5Dataset dataset) {
        try {
            return dataset.Read<double[]>();
        } catch {
            try {
                float[] floats = dataset.Read<float[]>();
                double[] result = new double[floats.Length];
                for (int i = 0; i < floats.Length; i++) {
                    result[i] = floats[i];
                }
                return result;
            } catch {
                int[] ints = dataset.Read<int[]>();
                double[] result = new double[ints.Length];
                for (int i = 0; i < ints.Length; i++) {
                    result[i] = ints[i];
                }
                return result;
            }
        }
    }

    static double[] TryReadOptionalDoubleArray(IH5Group file, string name) {
        try {
            return ReadAsDoubleArray(file.Dataset(name));
        } catch {
            return null;
        }
    }

    static string ReadStringAttribute(IH5Dataset dataset, string name) {
        try {
            return dataset.Attribute(name).Read<string>();
        } catch {
            return null;
        }
    }
}

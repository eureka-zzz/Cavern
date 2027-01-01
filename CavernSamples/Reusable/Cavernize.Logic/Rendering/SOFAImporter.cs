using System.Numerics;

using PureHDF;

using Cavern.Virtualizer;

namespace Cavernize.Logic.Rendering;

/// <summary>
/// Native reader for AES69 SOFA (Spatially Oriented Format for Acoustics) HRIR/BRIR files.
/// Loads all measured 3D directions for direct per-object binaural rendering.
/// </summary>
public static class SOFAImporter {
    /// <summary>
    /// Load every measurement in a SOFA file into an <see cref="ObjectHRTFDatabase"/>.
    /// </summary>
    public static ObjectHRTFDatabase Load(string path, float crossoverFrequency = 120f) {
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

        Vector3[] directions = new Vector3[measurements];
        double distanceSum = 0;
        int distanceCount = 0;
        for (int m = 0; m < measurements; m++) {
            double c0 = rawPos[m * 3];
            double c1 = rawPos[m * 3 + 1];
            double c2 = rawPos[m * 3 + 2];

            double radius;
            Vector3 dir;
            if (isCartesian) {
                // SOFA cartesian: +x front, +y left, +z up -> Cavern: +X right, +Y up, +Z front
                radius = Math.Sqrt(c0 * c0 + c1 * c1 + c2 * c2);
                dir = new Vector3((float)-c1, (float)c2, (float)c0);
            } else {
                // SOFA spherical: +az left, +el up -> Cavern: +X right, +Y up, +Z front
                double azRad = isRadians ? c0 : c0 * (Math.PI / 180.0);
                double elRad = isRadians ? c1 : c1 * (Math.PI / 180.0);
                radius = c2;
                double cosEl = Math.Cos(elRad);
                dir = new Vector3(
                    (float)(-Math.Sin(azRad) * cosEl),
                    (float)Math.Sin(elRad),
                    (float)(Math.Cos(azRad) * cosEl));
            }

            directions[m] = dir.LengthSquared() > 1e-12f ? Vector3.Normalize(dir) : Vector3.UnitZ;
            if (radius > 0 && !double.IsNaN(radius) && !double.IsInfinity(radius)) {
                distanceSum += radius;
                distanceCount++;
            }
        }
        float referenceDistance = distanceCount > 0 ? (float)(distanceSum / distanceCount) : 1f;

        double[] rawDelay = TryReadOptionalDoubleArray(file, "Data.Delay");

        float[][] leftIRs = new float[measurements][];
        float[][] rightIRs = new float[measurements][];
        int[] leftDelays = new int[measurements];
        int[] rightDelays = new int[measurements];
        float globalPeak = 0;

        for (int m = 0; m < measurements; m++) {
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

            leftIRs[m] = TrimTrailingZeros(left);
            rightIRs[m] = TrimTrailingZeros(right);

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
                leftDelays[m] = (int)Math.Round(Math.Max(0, dL - minDelay));
                rightDelays[m] = (int)Math.Round(Math.Max(0, dR - minDelay));
            }
        }

        if (globalPeak > 0) {
            float scale = 1f / globalPeak;
            for (int m = 0; m < measurements; m++) {
                ScaleInPlace(leftIRs[m], scale);
                ScaleInPlace(rightIRs[m], scale);
            }
        }

        ObjectHRTFPoint[] points = new ObjectHRTFPoint[measurements];
        for (int m = 0; m < measurements; m++) {
            points[m] = new ObjectHRTFPoint(directions[m], leftIRs[m], rightIRs[m], leftDelays[m], rightDelays[m]);
        }
        return new ObjectHRTFDatabase(points, sampleRate, referenceDistance, crossoverFrequency);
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

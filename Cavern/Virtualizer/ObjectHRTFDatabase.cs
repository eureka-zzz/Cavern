using System;
using System.Numerics;

using Cavern.Filters;

namespace Cavern.Virtualizer {
    /// <summary>
    /// A single measured 3D direction in an object-based HRTF/HRIR dataset.
    /// </summary>
    public readonly struct ObjectHRTFPoint {
        /// <summary>
        /// Unit direction vector in Cavern space (+X right, +Y up, +Z front).
        /// </summary>
        public Vector3 Direction { get; }

        /// <summary>
        /// Impulse response for the left ear.
        /// </summary>
        public float[] LeftIR { get; }

        /// <summary>
        /// Impulse response for the right ear.
        /// </summary>
        public float[] RightIR { get; }

        /// <summary>
        /// Explicit extra delay for the left ear in samples.
        /// </summary>
        public int LeftDelay { get; }

        /// <summary>
        /// Explicit extra delay for the right ear in samples.
        /// </summary>
        public int RightDelay { get; }

        /// <summary>
        /// Construct a measured HRTF point.
        /// </summary>
        public ObjectHRTFPoint(Vector3 direction, float[] leftIR, float[] rightIR, int leftDelay = 0, int rightDelay = 0) {
            float lenSq = direction.LengthSquared();
            Direction = lenSq > 1e-12f ? Vector3.Normalize(direction) : Vector3.UnitZ;
            LeftIR = leftIR;
            RightIR = rightIR;
            LeftDelay = Math.Max(0, leftDelay);
            RightDelay = Math.Max(0, rightDelay);
        }
    }

    /// <summary>
    /// Full-sphere HRTF/HRIR database for direct per-object binaural rendering without virtual-speaker panning.
    /// </summary>
    public sealed class ObjectHRTFDatabase {
        /// <summary>
        /// Sample rate of the impulse responses in Hz.
        /// </summary>
        public int SampleRate { get; }

        /// <summary>
        /// Measurement distance from the subject in meters.
        /// </summary>
        public float ReferenceDistance { get; }

        /// <summary>
        /// Bass crossover frequency in Hz below which audio bypasses HRIR convolution.
        /// </summary>
        public float CrossoverFrequency { get; }

        /// <summary>
        /// Total number of measured directions in the dataset.
        /// </summary>
        public int Count => points.Length;

        readonly ObjectHRTFPoint[] points;
        readonly Vector3[] directions;

        /// <summary>
        /// Create a direct object-based HRTF database from measured points.
        /// </summary>
        public ObjectHRTFDatabase(ObjectHRTFPoint[] points, int sampleRate, float referenceDistance = 1f, float crossoverFrequency = 120f) {
            if (points == null || points.Length == 0) {
                throw new ArgumentException("HRTF database must contain at least one measurement point.", nameof(points));
            }
            this.points = points;
            SampleRate = sampleRate;
            ReferenceDistance = referenceDistance > 0 ? referenceDistance : 1f;
            CrossoverFrequency = crossoverFrequency;

            directions = new Vector3[points.Length];
            for (int i = 0; i < points.Length; i++) {
                directions[i] = points[i].Direction;
            }
        }

        /// <summary>
        /// Find the index of the measured point closest to <paramref name="direction"/> on the unit sphere.
        /// </summary>
        public int FindNearest(Vector3 direction) {
            float lenSq = direction.LengthSquared();
            Vector3 unit = lenSq > 1e-12f ? Vector3.Normalize(direction) : Vector3.UnitZ;

            int bestIndex = 0;
            float bestDot = float.NegativeInfinity;
            Vector3[] dirs = directions;
            for (int i = 0; i < dirs.Length; i++) {
                float dot = Vector3.Dot(unit, dirs[i]);
                if (dot > bestDot) {
                    bestDot = dot;
                    bestIndex = i;
                }
            }
            return bestIndex;
        }

        /// <summary>
        /// Create a <see cref="DualConvolver"/> for the measurement at <paramref name="index"/>.
        /// </summary>
        public DualConvolver CreateConvolver(int index) {
            ref readonly ObjectHRTFPoint p = ref points[index];
            return new DualConvolver(p.LeftIR, p.RightIR, p.LeftDelay, p.RightDelay);
        }
    }
}

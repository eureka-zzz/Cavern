using System;
using System.Numerics;

using Cavern.Filters;

namespace Cavern.Virtualizer {
    /// <summary>
    /// Per-source direct binaural HRTF convolver with click-free linear crossfading on direction changes.
    /// </summary>
    sealed class ObjectHRTFProcessor {
        ObjectHRTFDatabase lastDatabase;
        Crossover lowCrossover;
        DualConvolver activeConvolver;
        DualConvolver fadingConvolver;
        int currentIndex = -1;

        float[] monoBuf = Array.Empty<float>();
        float[] leftBuf = Array.Empty<float>();
        float[] rightBuf = Array.Empty<float>();
        float[] fadeLeftBuf = Array.Empty<float>();
        float[] fadeRightBuf = Array.Empty<float>();

        /// <summary>
        /// Convolve mono source <paramref name="samples"/> using the closest HRIR in <paramref name="database"/>
        /// and accumulate into interleaved stereo <paramref name="stereoOutput"/>.
        /// </summary>
        public void Process(ObjectHRTFDatabase database, Vector3 direction, float[] samples, float gain, float[] stereoOutput, bool isLFE) {
            int length = samples.Length;
            if (length == 0 || gain == 0 || stereoOutput.Length < length * 2) {
                return;
            }

            if (isLFE) {
                float lfeGain = gain * .5f;
                for (int i = 0, outIdx = 0; i < length; i++, outIdx += 2) {
                    float s = samples[i] * lfeGain;
                    stereoOutput[outIdx] += s;
                    stereoOutput[outIdx + 1] += s;
                }
                return;
            }

            if (!ReferenceEquals(lastDatabase, database)) {
                lastDatabase = database;
                currentIndex = -1;
                activeConvolver = null;
                fadingConvolver = null;
                lowCrossover = database.CrossoverFrequency > 0
                    ? new Crossover(database.SampleRate, database.CrossoverFrequency)
                    : null;
            }

            int targetIndex = database.FindNearest(direction);
            if (targetIndex != currentIndex) {
                fadingConvolver = activeConvolver;
                activeConvolver = database.CreateConvolver(targetIndex);
                currentIndex = targetIndex;
            }

            EnsureBuffers(length);
            for (int i = 0; i < length; i++) {
                monoBuf[i] = samples[i] * gain;
            }

            float[] lowBand;
            float[] highBand;
            if (lowCrossover != null) {
                lowCrossover.Process(monoBuf);
                lowBand = lowCrossover.LowOutput;
                highBand = lowCrossover.HighOutput;
            } else {
                lowBand = null;
                highBand = monoBuf;
            }

            Array.Copy(highBand, leftBuf, length);
            Array.Copy(highBand, rightBuf, length);
            activeConvolver.Process(leftBuf, rightBuf);

            if (fadingConvolver != null) {
                Array.Copy(highBand, fadeLeftBuf, length);
                Array.Copy(highBand, fadeRightBuf, length);
                fadingConvolver.Process(fadeLeftBuf, fadeRightBuf);

                float invLen = 1f / length;
                for (int i = 0, outIdx = 0; i < length; i++, outIdx += 2) {
                    float t = i * invLen;
                    float oneMinusT = 1f - t;
                    float low = lowBand != null ? lowBand[i] * .5f : 0f;
                    stereoOutput[outIdx] += fadeLeftBuf[i] * oneMinusT + leftBuf[i] * t + low;
                    stereoOutput[outIdx + 1] += fadeRightBuf[i] * oneMinusT + rightBuf[i] * t + low;
                }
                fadingConvolver = null;
            } else {
                for (int i = 0, outIdx = 0; i < length; i++, outIdx += 2) {
                    float low = lowBand != null ? lowBand[i] * .5f : 0f;
                    stereoOutput[outIdx] += leftBuf[i] + low;
                    stereoOutput[outIdx + 1] += rightBuf[i] + low;
                }
            }
        }

        void EnsureBuffers(int length) {
            if (monoBuf.Length != length) {
                monoBuf = new float[length];
                leftBuf = new float[length];
                rightBuf = new float[length];
                fadeLeftBuf = new float[length];
                fadeRightBuf = new float[length];
            }
        }
    }
}

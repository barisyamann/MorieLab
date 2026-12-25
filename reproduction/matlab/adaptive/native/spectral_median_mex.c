#include "mex.h"
#include <stdint.h>
#include <stdlib.h>

#define GROUP_SIZE 16
#define GROUP_BITS 4
#define MAX_LEVELS (sizeof(mwSize) * 2)

typedef struct {
    double value;
    mwSize position;
} Sample;

typedef struct {
    uint32_t *counts[MAX_LEVELS];
    mwSize length[MAX_LEVELS];
    mwSize levels;
} Histogram;

static int compare_samples(const void *left, const void *right)
{
    const double a = ((const Sample *)left)->value;
    const double b = ((const Sample *)right)->value;
    return (a > b) - (a < b);
}

static Histogram new_histogram(mwSize count)
{
    Histogram h;
    h.levels = 0;
    do {
        h.length[h.levels] = count;
        h.counts[h.levels] = mxCalloc(count, sizeof(uint32_t));
        ++h.levels;
        count = (count - 1) / GROUP_SIZE + 1;
    } while (count > GROUP_SIZE);
    h.length[h.levels] = count;
    h.counts[h.levels] = mxCalloc(count, sizeof(uint32_t));
    ++h.levels;
    return h;
}

static void update(Histogram *h, mwSize rank, int delta)
{
    for (mwSize level = 0; level < h->levels; ++level) {
        if (delta > 0) {
            ++h->counts[level][rank];
        } else {
            --h->counts[level][rank];
        }
        rank >>= GROUP_BITS;
    }
}

static mwSize select_rank(const Histogram *h, uint32_t index)
{
    mwSize group = 0;
    for (mwSize remaining = h->levels; remaining > 0; --remaining) {
        const mwSize level = remaining - 1;
        group <<= GROUP_BITS;
        while (index >= h->counts[level][group]) {
            index -= h->counts[level][group];
            ++group;
        }
    }
    return group;
}

static void shift_row(Histogram *h, const mwSize *ranks, mwSize rows,
                      mwSize cols, mwSize width, mwSize row, mwSize col, int direction)
{
    const mwSize radius = width / 2;
    const mwSize leaving = direction > 0 ? (row + rows - radius) % rows : (row + radius) % rows;
    const mwSize entering = direction > 0 ? (row + radius + 1) % rows : (row + rows - radius - 1) % rows;
    for (mwSize dx = 0; dx < width; ++dx) {
        const mwSize offset = rows * ((col + cols - radius + dx) % cols);
        update(h, ranks[offset + leaving], -1);
        update(h, ranks[offset + entering], 1);
    }
}

static void shift_column(Histogram *h, const mwSize *ranks, mwSize rows,
                         mwSize cols, mwSize width, mwSize row, mwSize col)
{
    const mwSize radius = width / 2;
    const mwSize leaving = rows * ((col + cols - radius) % cols);
    const mwSize entering = rows * ((col + radius + 1) % cols);
    for (mwSize dy = 0; dy < width; ++dy) {
        const mwSize offset = (row + rows - radius + dy) % rows;
        update(h, ranks[leaving + offset], -1);
        update(h, ranks[entering + offset], 1);
    }
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 2 || nlhs != 1 || !mxIsDouble(prhs[0]) ||
        mxIsSparse(prhs[0]) || mxIsComplex(prhs[0]) ||
        mxGetNumberOfDimensions(prhs[0]) != 2 ||
        !mxIsDouble(prhs[1]) || mxIsComplex(prhs[1]) ||
        mxGetNumberOfElements(prhs[1]) != 1) {
        mexErrMsgIdAndTxt("MoireLab:MedianInput", "Provide a full real double matrix and odd window.");
    }
    const mwSize rows = mxGetM(prhs[0]);
    const mwSize cols = mxGetN(prhs[0]);
    const double requested = mxGetScalar(prhs[1]);
    if (!(requested >= 1 && requested <= rows && requested <= cols && requested <= 65535) ||
        requested != (mwSize)requested || (mwSize)requested % 2 != 1) {
        mexErrMsgIdAndTxt("MoireLab:MedianWidth", "Invalid periodic window width.");
    }
    const mwSize width = (mwSize)requested;
    const mwSize radius = width / 2;
    const mwSize count = rows * cols;
    const double *input = mxGetDoubles(prhs[0]);
    Sample *samples = mxMalloc(count * sizeof(*samples));
    mwSize *ranks = mxMalloc(count * sizeof(*ranks));
    for (mwSize i = 0; i < count; ++i) {
        if (!mxIsFinite(input[i])) {
            mexErrMsgIdAndTxt("MoireLab:MedianNonfinite", "Spectrum must be finite.");
        }
        samples[i] = (Sample){input[i], i};
    }
    qsort(samples, count, sizeof(*samples), compare_samples);
    for (mwSize i = 0; i < count; ++i) {
        ranks[samples[i].position] = i;
    }
    Histogram h = new_histogram(count);
    for (mwSize dx = 0; dx < width; ++dx) {
        const mwSize offset = rows * ((cols - radius + dx) % cols);
        for (mwSize dy = 0; dy < width; ++dy) {
            update(&h, ranks[offset + ((rows - radius + dy) % rows)], 1);
        }
    }
    plhs[0] = mxCreateDoubleMatrix(rows, cols, mxREAL);
    double *output = mxGetDoubles(plhs[0]);
    const uint32_t median = (uint32_t)(width * width / 2);
    for (mwSize col = 0; col < cols; ++col) {
        const int direction = col % 2 == 0 ? 1 : -1;
        mwSize row = direction > 0 ? 0 : rows - 1;
        for (mwSize step = 0; step < rows; ++step) {
            output[col * rows + row] = samples[select_rank(&h, median)].value;
            if (step + 1 < rows) {
                shift_row(&h, ranks, rows, cols, width, row, col, direction);
                row = direction > 0 ? row + 1 : row - 1;
            }
        }
        if (col + 1 < cols) {
            shift_column(&h, ranks, rows, cols, width, row, col);
        }
    }
    for (mwSize level = 0; level < h.levels; ++level) {
        mxFree(h.counts[level]);
    }
    mxFree(ranks);
    mxFree(samples);
}

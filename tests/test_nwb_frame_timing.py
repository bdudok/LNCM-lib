'''Frame times stored as a fixed rate, and interval tables in ascending start time (NWBExporter).'''
import datetime

import numpy
import pandas
from pynwb import NWBFile

from NWB_converter.NWBExporter import NWBExporter, fixed_rate_timing


def frame_times(jitter, n=1000, rate=20.000006):
    rng = numpy.random.default_rng(0)
    return 3.0 + numpy.arange(n) / rate + rng.uniform(-jitter, jitter, n)


def test_regular_frames_get_a_rate():
    timing = fixed_rate_timing(frame_times(0.0009))
    assert timing is not None
    numpy.testing.assert_allclose(timing['rate'], 20.000006, rtol=1e-4)
    assert abs(timing['starting_time'] - 3.0) < 1e-3


def test_irregular_frames_keep_timestamps():
    assert fixed_rate_timing(frame_times(0.0)[[0, 1, 2, 10, 11]]) is None
    times = frame_times(0.0)
    times[500:] += 0.005  # a 5 ms step
    assert fixed_rate_timing(times) is None


def test_intervals_sorted_by_start():
    exporter = NWBExporter.__new__(NWBExporter)
    exporter.nwbfile = NWBFile(session_description='x', identifier='x',
                               session_start_time=datetime.datetime.now(datetime.timezone.utc))
    df = pandas.DataFrame({'xlsx_index': [0, 1, 2], 'Start': [30.0, 10.0, 20.0], 'Stop': [35.0, 15.0, 25.0]})
    exporter.add_table_intervals('Sz', 'seizures', df, df['Start'].values, df['Stop'].values)
    table = exporter.nwbfile.intervals['Sz'].to_dataframe()
    assert table['start_time'].tolist() == [10.0, 20.0, 30.0]
    assert table['xlsx_index'].tolist() == [1, 2, 0]
    assert table['stop_time'].tolist() == [15.0, 25.0, 35.0]

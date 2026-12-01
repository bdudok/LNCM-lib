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


def test_opto_power_series():
    exporter = NWBExporter.__new__(NWBExporter)
    exporter.nwbfile = NWBFile(session_description='x', identifier='x',
                               session_start_time=datetime.datetime.now(datetime.timezone.utc))
    exporter.config = {'opto': {'excitation_lambda': 660, 'location': 'CA1', 'power': 0.23}}
    exporter.prefix = 'x'
    exporter.frame_time_values = numpy.arange(100) / 10
    exporter.n_frames = 100
    exporter.per_frame = {'starting_time': 0.0, 'rate': 10.0}
    pulses = pandas.DataFrame({'xlsx_index': [500, 100], 'Intensity': [0.8, 0.5], 'ImgFrame': [50, 10],
                               'Duration': [8.0, 10.0]})

    class Session:
        def export_opto(self):
            return {'pulses': pulses, 'stim_frames': [10, 50]}

    exporter.session = Session()
    exporter.add_opto()
    series = exporter.nwbfile.acquisition['OptoStimPower']
    assert series.site is exporter.nwbfile.ogen_sites['OptoStimSite']
    numpy.testing.assert_allclose(series.timestamps, [1.0, 1.01, 5.0, 5.008])
    numpy.testing.assert_allclose(series.data, [0.115, 0, 0.184, 0])

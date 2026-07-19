from geographiclib.geodesic import Geodesic
from math import radians, cos, sin

def gps_to_ned(lat, lon, alt, lat_ref, lon_ref, alt_ref):
    """
    Convert GPS coordinates to NED coordinates relative to a reference point.

    Parameters:
    lat (float): Latitude of the point in degrees.
    lon (float): Longitude of the point in degrees.
    alt (float): Altitude of the point in meters, AGL (height above home/ground).
    lat_ref (float): Latitude of the reference point in degrees.
    lon_ref (float): Longitude of the reference point in degrees.
    alt_ref (float): Unused for the vertical component - kept for signature
        compatibility. `alt` is already relative to home, so it is not an
        absolute MSL value that needs a reference subtracted.

    Returns:
    tuple: A tuple containing NED coordinates (north, east, down) in meters.
    """
    # Calculate the geodesic distance and azimuth from the reference point to the target point
    geod = Geodesic.WGS84
    g = geod.Inverse(lat_ref, lon_ref, lat, lon)

    # North and East components
    north = g['s12'] * cos(radians(g['azi1']))
    east = g['s12'] * sin(radians(g['azi1']))

    # Down component (NED: negative Z = up, positive Z = down).
    # `alt` is AGL, so height-above-home directly negates into "down".
    down = -alt

    return north, east, down
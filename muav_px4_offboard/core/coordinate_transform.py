"""Lat/lon <-> PX4 local frame, with PX4's own projection (MapProjection in src/lib/geo/geo.cpp).

PX4 projects on a sphere, not on the WGS84 ellipsoid. A setpoint has to be computed the same way, or the vehicle
flies off its lat/lon: 0.8 m at 400 m from the origin, 6 m at 3 km.
"""

from math import acos, asin, atan2, cos, degrees, hypot, radians, sin

EARTH_RADIUS = 6371000.0   # [m] CONSTANTS_RADIUS_OF_EARTH of PX4


def gps_to_ned(lat, lon, alt, lat_ref, lon_ref, alt_ref):
    """
    Convert GPS coordinates to NED coordinates relative to a reference point.

    Parameters:
    lat (float): Latitude of the point in degrees.
    lon (float): Longitude of the point in degrees.
    alt (float): Altitude of the point in meters, AGL (height above home/ground).
    lat_ref (float): Latitude of the reference point in degrees. For PX4 setpoints, the
        origin of its local frame (see local_origin), not the current position.
    lon_ref (float): Longitude of the reference point in degrees.
    alt_ref (float): Unused for the vertical component - kept for signature
        compatibility. `alt` is already relative to home, so it is not an
        absolute MSL value that needs a reference subtracted.

    Returns:
    tuple: A tuple containing NED coordinates (north, east, down) in meters.
    """
    phi, phi_ref, d_lon = radians(lat), radians(lat_ref), radians(lon - lon_ref)
    c = acos(max(-1.0, min(1.0, sin(phi_ref) * sin(phi) + cos(phi_ref) * cos(phi) * cos(d_lon))))
    k = c / sin(c) if c > 0.0 else 1.0

    north = k * (cos(phi_ref) * sin(phi) - sin(phi_ref) * cos(phi) * cos(d_lon)) * EARTH_RADIUS
    east = k * cos(phi) * sin(d_lon) * EARTH_RADIUS

    # Down component (NED: negative Z = up, positive Z = down).
    # `alt` is AGL, so height-above-home directly negates into "down".
    down = -alt

    return north, east, down


def ned_to_gps(north, east, lat_ref, lon_ref):
    """Inverse of gps_to_ned: (lat, lon) in degrees of a north/east offset in meters."""
    x, y = north / EARTH_RADIUS, east / EARTH_RADIUS
    c = hypot(x, y)
    if c == 0.0:
        return lat_ref, lon_ref
    phi_ref = radians(lat_ref)
    lat = asin(cos(c) * sin(phi_ref) + x * sin(c) * cos(phi_ref) / c)
    d_lon = atan2(y * sin(c), c * cos(phi_ref) * cos(c) - x * sin(phi_ref) * sin(c))
    return degrees(lat), lon_ref + degrees(d_lon)


def local_origin(local_position):
    """(lat, lon, alt) of the origin of PX4's local frame, from a VehicleLocalPosition. None if it has none yet.

    Setpoints are relative to this point, which is not where the vehicle is once it has moved.
    """
    if local_position is None or not local_position.xy_global:
        return None
    return local_position.ref_lat, local_position.ref_lon, local_position.ref_alt

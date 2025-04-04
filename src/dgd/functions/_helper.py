def get_version_numerical(version_string):
    """returns a list of major, minor and micro"""
    version_short = version_string.split(" ")[0].split(".")
    return [int(x) for x in version_short]

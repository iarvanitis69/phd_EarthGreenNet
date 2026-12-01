"""Architecture dispatch: the original ray FNN remains the default."""

def architecture_name(settings):
    name=settings.get('architecture','fnn')
    if name not in ('fnn','eikonal'):raise ValueError('architecture must be fnn or eikonal')
    return name


def load_problem(input_file,event_ids,config_path,settings):
    if architecture_name(settings)=='eikonal':
        from .eikonal_data import load_eikonal
        return load_eikonal(input_file,event_ids,config_path,settings)
    from .data import load_rays
    return (*load_rays(input_file,event_ids=event_ids,geometry_config=config_path),None)


def make_model(profiles,edges,settings,geometry=None,*,beta_initial=None):
    from .dispersion import dispersion_settings,dispersive_model
    if dispersion_settings(settings)['enabled']:
        return dispersive_model(profiles,edges,settings,geometry,0. if beta_initial is None else beta_initial)
    if architecture_name(settings)=='eikonal':
        from .eikonal import EikonalEarthGreenNet
        if geometry is None:raise ValueError('Missing Eikonal grid and source/station geometry')
        return EikonalEarthGreenNet(profiles,edges,geometry)
    from .model import EarthGreenNet
    return EarthGreenNet(*profiles,edges,reference_centered=True)

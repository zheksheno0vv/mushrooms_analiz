from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn


mushroom_app = FastAPI()

model = joblib.load('mush_model.job.pkl')
scaler = joblib.load('scaler.job.pkl')



class MushroomFeatures(BaseModel):
    cap_shape: str
    cap_surface: str
    cap_color: str
    bruises: str
    odor: str
    gill_attachment: str
    gill_spacing: str
    gill_size: str
    gill_color: str
    stalk_shape: str
    stalk_root: str
    stalk_surface_above_ring: str
    stalk_surface_below_ring: str
    stalk_color_above_ring: str
    stalk_color_below_ring: str
    veil_type: str
    veil_color: str
    ring_number: str
    ring_type: str
    spore_print_color: str
    population: str
    habitat: str


@mushroom_app.post('/predict')
async def predict(person: MushroomFeatures):
    person_dict = person.dict()

    new_cap_shape = person_dict.pop('cap_shape')
    new_cap_shape_1_0 = [
        1 if new_cap_shape == 'c' else 0,
        1 if new_cap_shape == 'f' else 0,
        1 if new_cap_shape == 'k' else 0,
        1 if new_cap_shape == 's' else 0,
        1 if new_cap_shape == 'x' else 0,
    ]
    new_cap_surface = person_dict.pop('cap_surface')
    new_cap_surface_1_0 = [
        1 if new_cap_surface == 'g' else 0,
        1 if new_cap_surface == 's' else 0,
        1 if new_cap_surface == 'y' else 0,
    ]
    new_cap_color = person_dict.pop('cap_color')
    new_cap_color_1_0 = [
        1 if new_cap_color == 'c' else 0,
        1 if new_cap_color == 'e' else 0,
        1 if new_cap_color == 'g' else 0,
        1 if new_cap_color == 'n' else 0,
        1 if new_cap_color == 'p' else 0,
        1 if new_cap_color == 'r' else 0,
        1 if new_cap_color == 'u' else 0,
        1 if new_cap_color == 'w' else 0,
        1 if new_cap_color == 'y' else 0,
    ]
    new_bruises = person_dict.pop('bruises')
    new_bruises_1_0 = [
        1 if new_bruises == 't' else 0,
    ]
    new_odor = person_dict.pop('odor')
    new_odor_1_0 = [
        1 if new_odor == 'c' else 0,
        1 if new_odor == 'f' else 0,
        1 if new_odor == 'l' else 0,
        1 if new_odor == 'm' else 0,
        1 if new_odor == 'n' else 0,
        1 if new_odor == 'p' else 0,
        1 if new_odor == 's' else 0,
        1 if new_odor == 'y' else 0,
    ]
    new_gill_attachment = person_dict.pop('gill_attachment')
    new_gill_attachment_1_0 = [
        1 if new_gill_attachment == 'f' else 0,
    ]
    new_gill_spacing = person_dict.pop('gill_spacing')
    new_gill_spacing_1_0 = [
        1 if new_gill_spacing == 'w' else 0,
    ]
    new_gill_size = person_dict.pop('gill_size')
    new_gill_size_1_0 = [
        1 if new_gill_size == 'n' else 0,
    ]
    new_gill_color = person_dict.pop('gill_color')
    new_gill_color_1_0 = [
        1 if new_gill_color == 'e' else 0,
        1 if new_gill_color == 'g' else 0,
        1 if new_gill_color == 'h' else 0,
        1 if new_gill_color == 'k' else 0,
        1 if new_gill_color == 'n' else 0,
        1 if new_gill_color == 'o' else 0,
        1 if new_gill_color == 'p' else 0,
        1 if new_gill_color == 'r' else 0,
        1 if new_gill_color == 'u' else 0,
        1 if new_gill_color == 'w' else 0,
        1 if new_gill_color == 'y' else 0,
    ]
    new_stalk_shape = person_dict.pop('stalk_shape')
    new_stalk_shape_1_0 = [
        1 if new_stalk_shape == 't' else 0,
    ]
    new_stalk_root = person_dict.pop('stalk_root')
    new_stalk_root_1_0 = [
        1 if new_stalk_root == 'c' else 0,
        1 if new_stalk_root == 'e' else 0,
        1 if new_stalk_root == 'r' else 0,
    ]
    new_stalk_surface_above_ring = person_dict.pop('stalk_surface_above_ring')
    new_stalk_surface_above_ring_1_0 = [
        1 if new_stalk_surface_above_ring == 'k' else 0,
        1 if new_stalk_surface_above_ring == 's' else 0,
        1 if new_stalk_surface_above_ring == 'y' else 0,
    ]
    new_stalk_surface_below_ring = person_dict.pop('stalk_surface_below_ring')
    new_stalk_surface_below_ring_1_0 = [
        1 if new_stalk_surface_below_ring == 'k' else 0,
        1 if new_stalk_surface_below_ring == 's' else 0,
        1 if new_stalk_surface_below_ring == 'y' else 0,
    ]
    new_stalk_color_above_ring = person_dict.pop('stalk_color_above_ring')
    new_stalk_color_above_ring_1_0 = [
        1 if new_stalk_color_above_ring == 'c' else 0,
        1 if new_stalk_color_above_ring == 'e' else 0,
        1 if new_stalk_color_above_ring == 'g' else 0,
        1 if new_stalk_color_above_ring == 'n' else 0,
        1 if new_stalk_color_above_ring == 'o' else 0,
        1 if new_stalk_color_above_ring == 'p' else 0,
        1 if new_stalk_color_above_ring == 'w' else 0,
        1 if new_stalk_color_above_ring == 'y' else 0,
    ]
    new_stalk_color_below_ring = person_dict.pop('stalk_color_below_ring')
    new_stalk_color_below_ring_1_0 = [
        1 if new_stalk_color_below_ring == 'c' else 0,
        1 if new_stalk_color_below_ring == 'e' else 0,
        1 if new_stalk_color_below_ring == 'g' else 0,
        1 if new_stalk_color_below_ring == 'n' else 0,
        1 if new_stalk_color_below_ring == 'o' else 0,
        1 if new_stalk_color_below_ring == 'p' else 0,
        1 if new_stalk_color_below_ring == 'w' else 0,
        1 if new_stalk_color_below_ring == 'y' else 0,
    ]
    new_veil_color = person_dict.pop('veil_color')
    new_veil_color_1_0 = [
        1 if new_veil_color == 'o' else 0,
        1 if new_veil_color == 'w' else 0,
        1 if new_veil_color == 'y' else 0,
    ]
    new_ring_number = person_dict.pop('ring_number')
    new_ring_number_1_0 = [
        1 if new_ring_number == 'o' else 0,
        1 if new_ring_number == 't' else 0,
    ]
    new_ring_type = person_dict.pop('ring_type')
    new_ring_type_1_0 = [
        1 if new_ring_type == 'f' else 0,
        1 if new_ring_type == 'l' else 0,
        1 if new_ring_type == 'n' else 0,
        1 if new_ring_type == 'p' else 0,
    ]
    new_spore_print_color = person_dict.pop('spore_print_color')
    new_spore_print_color_1_0 = [
        1 if new_spore_print_color == 'h' else 0,
        1 if new_spore_print_color == 'k' else 0,
        1 if new_spore_print_color == 'n' else 0,
        1 if new_spore_print_color == 'o' else 0,
        1 if new_spore_print_color == 'r' else 0,
        1 if new_spore_print_color == 'u' else 0,
        1 if new_spore_print_color == 'w' else 0,
        1 if new_spore_print_color == 'y' else 0,
    ]
    new_population = person_dict.pop('population')
    new_population_1_0 = [
        1 if new_population == 'c' else 0,
        1 if new_population == 'n' else 0,
        1 if new_population == 's' else 0,
        1 if new_population == 'v' else 0,
        1 if new_population == 'y' else 0,
    ]
    new_habitat = person_dict.pop('habitat')
    new_habitat_1_0 = [
        1 if new_habitat == 'g' else 0,
        1 if new_habitat == 'l' else 0,
        1 if new_habitat == 'm' else 0,
        1 if new_habitat == 'p' else 0,
        1 if new_habitat == 'u' else 0,
        1 if new_habitat == 'w' else 0,
    ]
    features = (new_cap_shape_1_0 + new_cap_surface_1_0 + new_cap_color_1_0 + new_bruises_1_0 + new_odor_1_0 +
                new_gill_attachment_1_0 + new_gill_spacing_1_0 + new_gill_size_1_0 + new_gill_color_1_0 +
                new_stalk_shape_1_0 + new_stalk_root_1_0 + new_stalk_surface_above_ring_1_0 +
                new_stalk_surface_below_ring_1_0 + new_stalk_color_above_ring_1_0 + new_stalk_color_below_ring_1_0 +
                new_veil_color_1_0 + new_ring_number_1_0 + new_ring_type_1_0 + new_spore_print_color_1_0 +
                new_population_1_0 + new_habitat_1_0)

    prediction = model.predict([features])[0]
    probability = model.predict_proba([features])[0][1]

    return {
        "class": bool(prediction),
        "probability": round(probability, 2)
    }


if __name__ == '__main__':
    uvicorn.run(mushroom_app, host='127.0.0.1', port=8002)
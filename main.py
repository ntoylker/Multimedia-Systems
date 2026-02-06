from level_1.aac_coder import demo_level_1

# Run demo with default test file
demo_level_1('material/LicorDeCalandraca.wav')

# Or use encoder/decoder directly
from level_1.aac_coder import aac_coder_1, i_aac_coder_1

aac_seq = aac_coder_1('input.wav')
output_audio, sr = i_aac_coder_1(aac_seq)
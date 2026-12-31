"""Check "The Fifteenth Touch" by measuring it.

  Blender -b fifteenth-touch.blend --factory-startup --disable-autoexec --python-exit-code 1 -P verify.py
  ... -P verify.py -- --only gaze,blink      run some checks
  ... -P verify.py -- --list                 names of the checks

Every check moves something and measures the result on evaluated geometry. Nothing is saved.
Last line: VERIFY_OK {json} or VERIFY_FAIL {json}; exit code 0 or 1.
"""
import sys, json, math, os, collections, time, hashlib
T0 = time.time()
def finish(ok, info):
    info['seconds'] = round(time.time() - T0, 1)
    print(('VERIFY_OK ' if ok else 'VERIFY_FAIL ') + json.dumps(info, ensure_ascii=False, sort_keys=True), flush=True); sys.stdout.flush(); os._exit(0 if ok else 1)
try:
    import bpy, numpy as np
    from mathutils import Vector, Matrix
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
except Exception as e:
    finish(False, {'error': 'run this inside Blender: ' + str(e)})
np.seterr(all='ignore')      # Accelerate raises spurious flags in matmul
CHECKS = {}
def check(f): CHECKS[f.__name__] = f; return f
class Bad(Exception): pass
D = bpy.data; O = D.objects
FPS, FRAMES = 24, 132
EXPECT = json.loads(r'''{"pose":{"CTL_torso":[[-0.012,0.0,0.004],[0.0,-0.0,0.0]],"spine":[[0.0,0.0,0.0],[0.02618,0.0,0.017453]],"chest":[[0.0,0.0,0.0],[0.017453,0.0,0.017453]],"upper_chest":[[0.0,0.0,0.0],[0.034907,0.0,-0.017453]],"neck":[[0.0,0.0,0.0],[0.05236,0.087266,0.0]],"head":[[0.0,0.0,0.0],[-0.05236,-0.069813,-0.034907]],"clavicle.L":[[0.0,0.0,0.0],[0.0,0.0,-0.069813]],"f_index_1.L":[[0.0,0.0,0.0],[0.274077,0.0,0.15551]],"f_index_2.L":[[0.0,0.0,0.0],[1.658063,0.0,0.0]],"f_index_3.L":[[0.0,0.0,0.0],[0.95925,0.0,0.0]],"f_middle_1.L":[[0.0,0.0,0.0],[0.441562,0.0,-0.242577]],"f_middle_2.L":[[0.0,0.0,0.0],[1.548408,0.0,0.0]],"f_middle_3.L":[[0.0,0.0,0.0],[1.658063,0.0,0.0]],"f_ring_1.L":[[0.0,0.0,0.0],[0.547667,0.0,-0.037669]],"f_ring_2.L":[[0.0,0.0,0.0],[1.171499,0.0,0.0]],"f_ring_3.L":[[0.0,0.0,0.0],[1.617531,0.0,0.0]],"f_little_1.L":[[0.0,0.0,0.0],[0.690512,0.0,-0.004953]],"f_little_2.L":[[0.0,0.0,0.0],[0.905505,0.0,0.0]],"f_little_3.L":[[0.0,0.0,0.0],[1.658063,0.0,0.0]],"thumb_1.L":[[0.0,0.0,0.0],[-0.952628,-0.540852,-0.15111]],"thumb_2.L":[[0.0,0.0,0.0],[1.134464,0.0,0.053727]],"thumb_3.L":[[0.0,0.0,0.0],[0.238805,0.0,0.0]],"clavicle.R":[[0.0,0.0,0.0],[0.0,0.0,0.034907]],"f_index_1.R":[[0.0,0.0,0.0],[0.20418,0.0,0.033119]],"f_index_2.R":[[0.0,0.0,0.0],[0.743389,0.0,0.0]],"f_index_3.R":[[0.0,0.0,0.0],[1.243884,0.0,0.0]],"f_middle_1.R":[[0.0,0.0,0.0],[0.981834,0.0,-0.051346]],"f_middle_2.R":[[0.0,0.0,0.0],[0.923296,0.0,0.0]],"f_middle_3.R":[[0.0,0.0,0.0],[0.697772,0.0,0.0]],"f_ring_1.R":[[0.0,0.0,0.0],[1.11712,0.0,-0.070191]],"f_ring_2.R":[[0.0,0.0,0.0],[1.757715,0.0,0.0]],"f_ring_3.R":[[0.0,0.0,0.0],[0.590133,0.0,0.0]],"f_little_1.R":[[0.0,0.0,0.0],[1.605703,0.0,-0.091189]],"f_little_2.R":[[0.0,0.0,0.0],[0.551298,0.0,0.0]],"f_little_3.R":[[0.0,0.0,0.0],[0.034907,0.0,0.0]],"thumb_1.R":[[0.0,0.0,0.0],[0.334468,-0.6282,-0.301515]],"thumb_2.R":[[0.0,0.0,0.0],[0.481581,0.0,0.026489]],"thumb_3.R":[[0.0,0.0,0.0],[-0.068867,0.0,0.0]],"CTL_hand.L":[[-0.039145,-0.03578,-0.033116],[0.964292,0.142548,-0.217897,-0.048389]],"CTL_elbow.L":[[0.45,-0.05,-0.03],[1.0,0.0,0.0,0.0]],"CTL_hand.R":[[0.026699,-0.035955,0.034543],[0.931302,0.239304,0.062644,0.267369]],"CTL_elbow.R":[[-0.2,0.05,-0.06],[1.0,0.0,0.0,0.0]]},"defaults":{"blink_L":0.0,"blink_R":0.0,"brow_raise":0.0,"brow_furrow":0.0,"smile":0.0,"lips_press":0.0,"nostril_flare":0.0,"lower_lid":0.0,"breath":0.0,"flyaway_amount":1.0,"hair_tone":0.8,"sweat":1.0,"bun_size":1.0,"fold_strength":1.0,"mask_wire_mm":1.0},"census":{"modifiers":{"BEVEL":11,"ARMATURE":7,"SUBSURF":14,"SOLIDIFY":11,"NODES":35,"CLOTH":2,"COLLISION":1,"ARRAY":1,"MULTIRES":1},"constraints":{"DAMPED_TRACK":2,"LIMIT_ROTATION":2,"IK":4,"COPY_ROTATION":4},"drivers":23,"bones":64,"deform_bones":52,"materials":38,"node_groups":11,"actions":3,"shape_keys":30,"images":3,"cameras":12,"lights":6,"collections":7},"objects":["Apparatus foot","Apparatus stand","Back","Backdrop","Breeches","Breeches back seam","Breeches front seam","Breeches hem piping","Breeches knee seam","Breeches side_L seam","Breeches side_R seam","Brows","Bun","Bun core","CONTROLS","Caruncle.L","Caruncle.R","Crotch strap","Crotch strap piping","Epee","Epee bell guard","Epee blade","Epee grip","Epee guard pad","Epee pommel","Epee tip","Eye","Eye light","EyeShell.L","EyeShell.R","Face","Fill","Flyaways","Front","Full","GAZE","Gauntlet piping","Glove","Glove gauntlet","Hair","Hair light","Hairline","Half","Hall floor","Head frame","Hit lamp dark","Hit lamp lit","Iris.L","Iris.R","Jacket","Jacket armhole seam","Jacket back seam","Jacket collar seam","Jacket hem piping","Jacket placket","Jacket side_L seam","Jacket side_R seam","Jacket sleeve_L seam","Jacket sleeve_R seam","Key softbox","Lab breeches","Lab jacket","Lab mannequin","Lashes","Left","Lower lashes","Mask","Mask bib","Mask bib piping","Mask lining","Mask mesh wires","Mask rim","Mask tongue","MaskHand","Piste plate 1","Piste plate 2","Piste plate 3","Piste plate 4","Piste ramp L","Piste ramp R","Piste ribs","Portrait","Profile","Pupil.L","Pupil.R","Rear","Rig","Rim cool","Rim left","Scoring apparatus","Shoe laces.L","Shoe laces.R","Shoe sole.L","Shoe sole.R","Shoe upper.L","Shoe upper.R","Sideburns","Skin","Socks","Sweat beads","SwordHand","Tear line","Vellus","Zip pull"],"layout":{"Skin":[0.15147,-0.09998,1.20956],"EyeShell.L":[0.0222,-0.15965,1.52086],"EyeShell.R":[-0.04328,-0.16506,1.51988],"Iris.L":[0.02357,-0.16973,1.52141],"Iris.R":[-0.04183,-0.17515,1.52043],"Pupil.L":[0.02344,-0.16891,1.52136],"Pupil.R":[-0.04197,-0.17432,1.52038],"Tear line":[-0.00997,-0.16981,1.51629],"Caruncle.L":[0.01392,-0.16895,1.51904],"Caruncle.R":[-0.03343,-0.17304,1.51834],"Sweat beads":[-0.01571,-0.15404,1.52805],"Hair":[-0.02141,-0.07874,1.54121],"Hairline":[-0.02135,-0.08957,1.53877],"Bun":[-0.03067,0.012,1.49913],"Bun core":[-0.028,0.00926,1.49622],"Flyaways":[-0.01881,-0.08169,1.54067],"Sideburns":[-0.01755,-0.10392,1.52788],"Brows":[-0.01194,-0.16621,1.5433],"Lashes":[-0.00917,-0.1756,1.52365],"Lower lashes":[-0.00808,-0.17295,1.5133],"Vellus":[-0.01993,-0.1146,1.48229],"Jacket":[0.02923,-0.01537,1.15675],"Breeches":[-0.00881,-0.01005,0.70319],"Jacket armhole seam":[-0.01182,-0.00884,1.27371],"Jacket collar seam":[-0.01991,-0.04903,1.37195],"Jacket back seam":[-0.02079,0.04433,1.18682],"Jacket side_L seam":[0.1231,0.00069,1.05988],"Jacket sleeve_L seam":[0.23576,0.00911,1.05076],"Jacket side_R seam":[-0.14814,0.00092,1.05371],"Jacket sleeve_R seam":[-0.21109,0.00318,1.03269],"Jacket hem piping":[0.03487,-0.02926,1.16421],"Breeches front seam":[-0.0011,-0.08429,0.86492],"Breeches back seam":[-0.02103,0.06806,0.86402],"Breeches knee seam":[-0.00665,0.00172,0.4694],"Breeches side_L seam":[0.14406,0.01376,0.70814],"Breeches side_R seam":[-0.16507,0.0108,0.70631],"Breeches hem piping":[-0.00707,-0.02818,0.70513],"Jacket placket":[-0.01543,-0.13896,1.15416],"Zip pull":[-0.01654,-0.11694,1.38114],"Socks":[-0.0045,0.02091,0.26716],"Glove":[-0.27105,-0.04024,0.83322],"Glove gauntlet":[-0.26512,0.0038,0.95013],"Gauntlet piping":[-0.24972,0.04301,0.99457],"Crotch strap":[-0.012,-0.00945,0.80239],"Crotch strap piping":[-0.012,-0.00936,0.80236],"Shoe upper.L":[0.14209,-0.02753,0.05102],"Shoe sole.L":[0.14185,-0.027,0.0144],"Shoe laces.L":[-0.0,0.0,-0.0],"Shoe upper.R":[-0.14209,-0.02753,0.05102],"Shoe sole.R":[-0.14185,-0.027,0.0144],"Shoe laces.R":[0.0,0.0,-0.0],"Epee":[-0.25242,-0.02484,0.8245],"Epee bell guard":[-0.2618,-0.08122,0.76428],"Epee blade":[-0.31463,-0.40578,0.41189],"Epee grip":[-0.25327,-0.03208,0.8168],"Epee guard pad":[-0.26496,-0.09621,0.74888],"Epee pommel":[-0.23994,0.04599,0.89958],"Epee tip":[-0.37543,-0.7164,0.07461],"Mask":[0.28439,-0.08645,0.91415],"Mask bib":[0.24537,0.04221,0.87923],"Mask bib piping":[0.28439,-0.08645,0.91415],"Mask lining":[0.35617,-0.12486,0.94616],"Mask mesh wires":[0.27458,-0.08371,0.91796],"Mask rim":[0.31033,-0.06965,0.92344],"Mask tongue":[0.39885,-0.10376,0.9709],"Piste plate 1":[0.0,-2.35,-0.011],"Piste plate 2":[0.0,-1.15,-0.011],"Piste plate 3":[0.0,0.05,-0.011],"Piste plate 4":[0.0,1.25,-0.011],"Piste ramp R":[-0.8,-0.55,-0.0165],"Piste ramp L":[0.8,-0.55,-0.0165],"Hall floor":[0.0,-0.73,-0.034],"Piste ribs":[0.0,-0.59,0.0002],"Scoring apparatus":[1.02,5.2,1.32],"Apparatus stand":[1.02,5.2,0.6],"Apparatus foot":[1.02,5.2,-0.012],"Hit lamp lit":[0.9,5.118,1.33],"Hit lamp dark":[1.14,5.118,1.33],"Backdrop":[0.0,8.6,2.4],"Key softbox":[-1.55,-1.45,2.15],"Rim cool":[1.15,1.35,2.05],"Rim left":[-1.2,1.5,1.7],"Fill":[1.7,-1.7,1.25],"Hair light":[-0.35,0.15,2.55],"Eye light":[-0.42,-1.55,1.8],"Full":[-1.05,-4.7,1.12],"Half":[-1.0,-2.6,1.36],"Portrait":[-0.82,-1.5,1.565],"Profile":[-1.76856,-0.19281,1.52969],"Back":[-1.04631,1.39369,1.77473],"Eye":[-0.17282,-0.72166,1.47472],"Front":[-0.09173,-1.68336,1.35646],"Face":[-0.41636,-1.42218,1.40036],"MaskHand":[0.45,-1.6,1.15],"SwordHand":[-1.0,-1.2,1.05],"Left":[3.6,-2.6,1.2],"Rear":[-1.5,3.9,1.3],"Rig":[0.0,0.0,0.0],"Head frame":[-0.01134,0.0914,0.00221],"GAZE":[1.1,-8.6,1.95]},"camera":"Full","lamps":{"Eye light":{"type":"AREA","energy_W":[1.9],"colour":[1.0,0.97,0.94],"size":[0.16,0.16],"renders":true,"place":[0.96103,0.05356,-0.27122,-0.42,-0.27646,0.18618,-0.94282,-1.55,-0.0,0.98105,0.19373,1.8,0.0,0.0,0.0,1.0]},"Fill":{"type":"AREA","energy_W":[7.0],"colour":[0.8,0.88,1.0],"size":[1.4,1.6],"renders":true,"place":[0.70711,-0.04403,0.70573,1.7,0.70711,0.04403,-0.70573,-1.7,0.0,0.99806,0.06227,1.25,0.0,0.0,0.0,1.0]},"Hair light":{"type":"AREA","energy_W":[9.0],"colour":[1.0,0.96,0.92],"size":[0.55,0.55],"renders":true,"place":[-0.4369,0.83717,-0.32903,-0.35,-0.89951,-0.40662,0.15982,0.15,-0.0,0.36579,0.9307,2.55,0.0,0.0,0.0,1.0]},"Key softbox":{"type":"AREA","energy_W":[92.0],"colour":[1.0,0.955,0.9],"size":[0.95,1.35],"renders":true,"place":[0.67029,0.28535,-0.68505,-1.55,-0.7421,0.25773,-0.61875,-1.45,-0.0,0.92312,0.38451,2.15,0.0,0.0,0.0,1.0]},"Rim cool":{"type":"AREA","energy_W":[34.0],"colour":[0.74,0.86,1.0],"size":[0.4,1.7],"renders":true,"place":[-0.76124,-0.25259,0.59725,1.15,0.64847,-0.29651,0.70112,1.35,-0.0,0.92102,0.38951,2.05,0.0,0.0,0.0,1.0]},"Rim left":{"type":"AREA","energy_W":[10.0],"colour":[0.8,0.9,1.0],"size":[0.35,1.4],"renders":true,"place":[-0.78087,0.18625,-0.59628,-1.2,-0.6247,-0.23281,0.74536,1.5,-0.0,0.95452,0.29814,1.7,0.0,0.0,0.0,1.0]},"world":{"strength":[1.0],"exposure":[0.0,1.0],"view":true},"camera Back":{"lens":[130.0,36.0,0.0,0.0],"focus":[1.0,1.76547,32.0],"place":[-0.80932,0.09012,-0.58041,-1.04631,-0.58736,-0.12418,0.79974,1.39369,0.0,0.98816,0.15344,1.77473,0.0,0.0,0.0,1.0]},"camera Eye":{"lens":[150.0,36.0,0.0,0.0],"focus":[1.0,0.56236,22.0],"place":[0.97788,-0.01586,-0.20856,-0.17282,-0.20916,-0.07415,-0.97507,-0.72166,0.0,0.99712,-0.07583,1.47472,0.0,0.0,0.0,1.0]},"camera Face":{"lens":[150.0,36.0,0.0,0.0],"focus":[1.0,1.35063,40.0],"place":[0.95673,-0.02095,-0.29021,-0.41636,-0.29096,-0.0689,-0.95425,-1.42218,0.0,0.9974,-0.07201,1.40036,0.0,0.0,0.0,1.0]},"camera Front":{"lens":[130.0,36.0,0.0,0.0],"focus":[1.0,1.60325,36.0],"place":[0.999,-0.00391,-0.04451,-0.09173,-0.04469,-0.08745,-0.99517,-1.68336,0.0,0.99616,-0.08754,1.35646,0.0,0.0,0.0,1.0]},"camera Full":{"lens":[86.0,36.0,0.0,0.0],"focus":[1.0,4.72662,5.6],"place":[0.97331,0.01339,-0.22912,-1.05,-0.22951,0.05678,-0.97165,-4.7,-0.0,0.9983,0.05834,1.12,0.0,0.0,0.0,1.0]},"camera Half":{"lens":[86.0,36.0,0.0,0.0],"focus":[1.0,2.69288,8.0],"place":[0.92659,0.02997,-0.37489,-1.0,-0.37608,0.07384,-0.92364,-2.6,0.0,0.99682,0.07969,1.36,0.0,0.0,0.0,1.0]},"camera Left":{"lens":[82.0,36.0,0.0,0.0],"focus":[0.0,10.0,2.8],"place":[0.58549,-0.05464,0.80884,3.6,0.81068,0.03946,-0.58416,-2.6,0.0,0.99773,0.0674,1.2,0.0,0.0,0.0,1.0]},"camera MaskHand":{"lens":[100.0,36.0,0.0,0.0],"focus":[1.0,1.56672,16.0],"place":[0.99324,-0.01667,0.11489,0.45,0.11609,0.14264,-0.98294,-1.6,-0.0,0.98963,0.14361,1.15,0.0,0.0,0.0,1.0]},"camera Portrait":{"lens":[125.0,36.0,0.0,0.0],"focus":[1.0,1.58553,36.0],"place":[0.86682,0.02455,-0.49801,-0.82,-0.49861,0.04267,-0.86577,-1.5,0.0,0.99879,0.04923,1.565,0.0,0.0,0.0,1.0]},"camera Profile":{"lens":[135.0,36.0,0.0,0.0],"focus":[1.0,1.75311,32.0],"place":[0.0769,0.01698,-0.99689,-1.76856,-0.99704,0.00131,-0.07689,-0.19281,0.0,0.99985,0.01703,1.52969,0.0,0.0,0.0,1.0]},"camera Rear":{"lens":[82.0,36.0,0.0,0.0],"focus":[0.0,10.0,2.8],"place":[-0.93335,0.03421,-0.35735,-1.5,-0.35898,-0.08894,0.9291,3.9,0.0,0.99545,0.09529,1.3,0.0,0.0,0.0,1.0]},"camera SwordHand":{"lens":[110.0,36.0,0.0,0.0],"focus":[1.0,1.33839,16.0],"place":[0.83321,0.09089,-0.54543,-1.0,-0.55295,0.13696,-0.82188,-1.2,0.0,0.9864,0.16438,1.05,0.0,0.0,0.0,1.0]},"emitter Hit lamp dark":{"strength":[0.12],"colour":[0.1,0.006,0.004,1.0]},"emitter Hit lamp lit":{"strength":[26.0],"colour":[0.1,1.0,0.3,1.0]}},"surfaces":{"Apparatus housing":{"Principled BSDF":"9e05f286","Texture Coordinate":"bf27e208","Noise Texture":"b2984c03","Bump":"6f2f9afc","Noise Texture.001":"d037da3e","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"ea75971f","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Backdrop cloth":{"Principled BSDF":"79184a87","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"Blade steel":{"Principled BSDF":"c92cea47","Texture Coordinate":"bf27e208","Mapping":"151872ca","Noise Texture":"db998de7","Bump":"12ca2bca","Noise Texture.001":"a2115f1f","Math":"6a03f1d7","Math.001":"6f2be248","Math.002":"2a620301","Math.003":"2e08600e","Material Output":"d00152b3","links":"2f4a893c"},"Brow hair":{"Hair BSDF":"a411d532","Hair tone":"e507da50","Material Output":"d00152b3","links":"f26f572d"},"Caruncle":{"Texture Coordinate":"bf27e208","Noise Texture":"1f5ccd68","Attribute":"d4e3e26e","Map Range":"e3353a6c","Mix":"ab2e2ca8","Attribute.001":"03322e77","Mix.001":"aa6b06ab","Map Range.001":"4c7c670c","Mix.002":"aead7571","Attribute.002":"d4e3e26e","Map Range.002":"ea14be5c","Mix.003":"11cf5d74","Principled BSDF":"b6a02a6a","Bump":"d8ed4d2b","Transparent BSDF":"af80a3f9","Mix Shader":"e466a7a5","Attribute.003":"d4e3e26e","Map Range.003":"b691e079","Material Output":"d00152b3","links":"2f6b6234"},"Eye shell":{"Texture Coordinate":"bf27e208","Separate XYZ":"ba9a1805","Math":"86196910","Math.001":"86196910","Math.002":"a229ed27","Math.003":"2167a300","Math.004":"c1c02c1d","Object Info":"4971fbe2","Noise Texture":"6f4db908","Math.005":"6a03f1d7","Math.006":"9c9b6dee","Map Range":"ff81c8a0","Math.007":"86196910","Map Range.001":"51cc1402","Map Range.002":"e94365d1","Math.008":"86196910","Math.009":"86196910","Noise Texture.001":"db977263","Vector Math":"6b2b18dc","Mapping":"002f82ed","Voronoi Texture":"eeb8c3f8","Map Range.003":"d723959e","Voronoi Texture.001":"a0358d70","Map Range.004":"3df3a021","Math.010":"4e9b240d","Noise Texture.002":"7790caa4","Map Range.005":"04cfd5f9","Math.011":"b69533c8","Map Range.006":"4197de01","Math.012":"2a6905e2","Math.013":"86196910","Math.014":"cd15ce8d","Math.015":"86196910","Math.016":"618b4534","Mix":"cc473fc0","Mix.001":"52c72302","Math.017":"2f1953ac","Mix.002":"fcd71d1a","Map Range.007":"2345a563","Math.018":"618b4534","Mix.003":"04fce095","Math.019":"b69533c8","Map Range.008":"8f83c8e9","Mix.004":"3da7970d","Sclera":"d4cdb5ac","Noise Texture.003":"c6cb5c9f","Bump":"e4d237a7","Cornea":"853cfca9","Transparent BSDF":"af80a3f9","Light Path":"f34fd115","Math.020":"2a6905e2","Mix Shader":"e466a7a5","Mix Shader.001":"e466a7a5","Material Output":"d00152b3","links":"983611b9"},"Fencing cotton":{"Attribute":"d380baf7","Separate XYZ":"ba9a1805","Texture Coordinate":"bf27e208","Separate XYZ.001":"ba9a1805","Math":"b69533c8","Map Range":"c5d90275","Mix":"12531b34","Math.001":"a229ed27","Math.002":"38f6abc4","Math.003":"f8fcd4ad","Math.004":"71c44f7a","Math.005":"de21d027","Math.006":"f8fcd4ad","Math.007":"6ed5276e","Math.008":"0cbdf4ce","Math.009":"a229ed27","Math.010":"38f6abc4","Math.011":"f8fcd4ad","Math.012":"71c44f7a","Math.013":"de21d027","Math.014":"f8fcd4ad","Math.015":"6ed5276e","Math.016":"0cbdf4ce","Noise Texture":"5a9edcfa","Noise Texture.001":"89ccbc84","Math.017":"4e9b240d","Math.018":"9ea5b5e8","Math.019":"a229ed27","Pucker":"974977a4","Weave":"49ed5cf6","Noise Texture.002":"468f1f9a","Map Range.001":"d298913b","Mix.001":"0202c0c9","Map Range.002":"270fa575","Mix.002":"b13c20a6","Principled BSDF":"5f829adf","Material Output":"d00152b3","links":"ea6fdbf5"},"Glove leather":{"Principled BSDF":"c5ce5e93","Texture Coordinate":"bf27e208","Noise Texture":"238c507b","Bump":"667651a0","Noise Texture.001":"f0354cd1","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"7d931640","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Grip rubber":{"Principled BSDF":"87877f9f","Texture Coordinate":"bf27e208","Noise Texture":"307f2a31","Bump":"32bd3dfb","Noise Texture.001":"ddf3b448","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"568ca142","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Guard aluminium":{"Principled BSDF":"924123f9","Texture Coordinate":"bf27e208","Mapping":"151872ca","Noise Texture":"305b816d","Bump":"285eb8bf","Noise Texture.001":"06885c25","Math":"6a03f1d7","Math.001":"6f2be248","Math.002":"0faa4bba","Math.003":"2e08600e","Material Output":"d00152b3","links":"2f4a893c"},"Guard pad":{"Principled BSDF":"be94069b","Texture Coordinate":"bf27e208","Noise Texture":"02a6523d","Bump":"6f2f9afc","Noise Texture.001":"fe535009","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"484e0385","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Hair":{"Hair BSDF":"64b8cb4f","Hair tone":"e507da50","Material Output":"d00152b3","links":"f26f572d"},"Hair core":{"Principled BSDF":"abf4525a","Material Output":"d00152b3","links":"e8101c21"},"Hall floor":{"Principled BSDF":"29dc7bd6","Texture Coordinate":"bf27e208","Noise Texture":"cac78ace","Bump":"69f8979b","Noise Texture.001":"38d6bc05","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"4f18c704","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Hit lamp dark":{"Lamp":"a4c7abd1","Material Output":"d00152b3","links":"d441630a"},"Hit lamp lit":{"Lamp":"6cba416f","Material Output":"d00152b3","links":"d441630a"},"Iris":{"Texture Coordinate":"bf27e208","Separate XYZ":"ba9a1805","Math":"86196910","Math.001":"86196910","Math.002":"a229ed27","Math.003":"2167a300","Math.004":"bd58c387","Math.005":"b253f1fd","Math.006":"a9021dd6","Math.007":"f8fcd4ad","Combine XYZ":"7f9a6903","Math.008":"5aee90d1","Math.009":"5aee90d1","Math.010":"f8407b85","Noise Texture":"d76728a1","Map Range":"94b5f158","Combine XYZ.001":"7f9a6903","Math.011":"9aceffa4","Math.012":"9aceffa4","Math.013":"bcfe43b8","Noise Texture.001":"e0c693f6","Map Range.001":"94b5f158","Combine XYZ.002":"7f9a6903","Math.014":"a9fe5b37","Math.015":"a9fe5b37","Math.016":"1909854c","Noise Texture.002":"e0c693f6","Math.017":"6a03f1d7","Math.018":"0525a962","Math.019":"a229ed27","Map Range.002":"09fa8178","Mix":"4d850ebd","Mix.001":"4508498d","Mix.002":"ba328597","Math.020":"bc4d6c4a","Mix.003":"20d9826a","Map Range.003":"7f1c6754","Mix.004":"58bcf3f5","Map Range.004":"e8d46b36","Mix.005":"d3e09ae9","Principled BSDF":"bd3ca1a3","Math.021":"4e9b240d","Math.022":"a229ed27","Bump":"258d492e","Material Output":"d00152b3","links":"3211553b"},"Lash hair":{"Hair BSDF":"7697a338","Hair tone":"bf72ba05","Material Output":"d00152b3","links":"f26f572d"},"Mannequin":{"Principled BSDF":"e7161918","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"Mask lining":{"Principled BSDF":"2f9c2ffa","Texture Coordinate":"bf27e208","Noise Texture":"307f2a31","Bump":"6cd91239","Noise Texture.001":"ddf3b448","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"5d458945","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Mask piping":{"Principled BSDF":"087bb845","Texture Coordinate":"bf27e208","Noise Texture":"62590f37","Bump":"6f2f9afc","Noise Texture.001":"67010fe7","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"7175ca1d","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Mask trim":{"Principled BSDF":"d5569393","Texture Coordinate":"bf27e208","Noise Texture":"1f5ccd68","Bump":"5d6efec9","Noise Texture.001":"e68ef11a","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"9df6b186","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Mask wire":{"Principled BSDF":"a2ee6e96","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"Piste aluminium":{"Principled BSDF":"1e99977e","Texture Coordinate":"bf27e208","Mapping":"151872ca","Noise Texture":"78e4069e","Bump":"105e1a70","Noise Texture.001":"c45d731f","Math":"6a03f1d7","Math.001":"6f2be248","Math.002":"5ffee73e","Math.003":"2e08600e","Material Output":"d00152b3","links":"2f4a893c"},"Piste edge":{"Principled BSDF":"b6f1a6d4","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"Pupil":{"Principled BSDF":"0f19187f","Material Output":"d00152b3","links":"e8101c21"},"Seam thread":{"Principled BSDF":"8a6f3b69","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"Seam welt":{"Attribute":"d380baf7","Separate XYZ":"ba9a1805","Texture Coordinate":"bf27e208","Separate XYZ.001":"ba9a1805","Math":"b69533c8","Map Range":"c5d90275","Mix":"12531b34","Math.001":"a229ed27","Math.002":"38f6abc4","Math.003":"f8fcd4ad","Math.004":"71c44f7a","Math.005":"de21d027","Math.006":"f8fcd4ad","Math.007":"6ed5276e","Math.008":"0cbdf4ce","Math.009":"a229ed27","Math.010":"38f6abc4","Math.011":"f8fcd4ad","Math.012":"71c44f7a","Math.013":"de21d027","Math.014":"f8fcd4ad","Math.015":"6ed5276e","Math.016":"0cbdf4ce","Noise Texture":"5a9edcfa","Noise Texture.001":"89ccbc84","Math.017":"4e9b240d","Math.018":"9ea5b5e8","Math.019":"a229ed27","Pucker":"974977a4","Weave":"49ed5cf6","Noise Texture.002":"468f1f9a","Map Range.001":"d298913b","Mix.001":"f771f058","Map Range.002":"270fa575","Mix.002":"3fbf57eb","Principled BSDF":"5f829adf","Material Output":"d00152b3","links":"ea6fdbf5"},"Shoe accent":{"Principled BSDF":"67ab6633","Texture Coordinate":"bf27e208","Noise Texture":"307f2a31","Bump":"6f2f9afc","Noise Texture.001":"ddf3b448","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"3df0791b","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Shoe lace":{"Principled BSDF":"55bc0039","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"Shoe sole":{"Principled BSDF":"eb80c1ea","Texture Coordinate":"bf27e208","Noise Texture":"3d0bad91","Bump":"6f2f9afc","Noise Texture.001":"f4b0fd8a","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"7175ca1d","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Shoe upper":{"Principled BSDF":"149de19b","Texture Coordinate":"bf27e208","Noise Texture":"5a9edcfa","Bump":"6f2f9afc","Noise Texture.001":"a2115f1f","Math":"6a03f1d7","Math.001":"6ed5276e","Math.002":"7d931640","Math.003":"2e08600e","Material Output":"d00152b3","links":"bf503f13"},"Skin":{"UV Map":"516cf780","SkinColor":"78f0f4a9","SkinHeight":"78f0f4a9","SkinMask":"78f0f4a9","Separate Color":"7980a210","Sweat amount":"e507da50","Attribute":"d380baf7","Lattice warp":"7aba24cd","Vector Math":"452142a9","Voronoi Texture":"cae71890","Map Range":"a4eca461","Voronoi Texture.001":"5da75391","Map Range.001":"3e8cab34","Noise Texture":"3050dfd9","Map Range.002":"e4b1e815","Math":"4620fa74","Math.001":"86196910","Math.002":"a5cf106d","Math.003":"86196910","Math.004":"bc4d6c4a","Noise Texture.001":"9452bc60","Math.005":"6ed5276e","Math.006":"a229ed27","Math.007":"5df996dc","Wrinkles":"c923adb7","Math.008":"a0e09001","Pores":"4ea05c8b","Micro relief":"8e869780","Math.009":"86196910","Noise Texture.002":"e7120f2c","Map Range.003":"901c6ab4","Math.010":"1f14824d","Math.011":"86196910","Math.012":"b5f3487e","Math.013":"e3b32820","Noise Texture.003":"02a6523d","Math.014":"6a03f1d7","Math.015":"5e28e7fb","Math.016":"a229ed27","Math.017":"db12e290","Math.018":"71c44f7a","Math.019":"6f2be248","Math.020":"71c44f7a","Math.021":"2726cbb0","Math.022":"6c70f68d","Mix":"2ae22dc6","Mix.001":"001b54fa","Skin BSDF":"ebf5d4fe","Math.023":"93b52fbe","Math.024":"a5e0a55b","Math.025":"a229ed27","Math.026":"3c86c9fb","Material Output":"d00152b3","links":"a112b1c1"},"Sock knit":{"Attribute":"d380baf7","Separate XYZ":"ba9a1805","Texture Coordinate":"bf27e208","Separate XYZ.001":"ba9a1805","Math":"b69533c8","Map Range":"c5d90275","Mix":"12531b34","Math.001":"a229ed27","Math.002":"785c1e20","Math.003":"f8fcd4ad","Math.004":"71c44f7a","Math.005":"b0d98450","Math.006":"f8fcd4ad","Math.007":"6ed5276e","Math.008":"0cbdf4ce","Math.009":"a229ed27","Math.010":"785c1e20","Math.011":"f8fcd4ad","Math.012":"71c44f7a","Math.013":"b0d98450","Math.014":"f8fcd4ad","Math.015":"6ed5276e","Math.016":"0cbdf4ce","Noise Texture":"5a9edcfa","Noise Texture.001":"89ccbc84","Math.017":"4e9b240d","Math.018":"9ea5b5e8","Math.019":"a229ed27","Pucker":"974977a4","Weave":"b2235988","Noise Texture.002":"468f1f9a","Map Range.001":"d298913b","Mix.001":"ffde68ff","Map Range.002":"270fa575","Mix.002":"0064c0c1","Principled BSDF":"5f829adf","Material Output":"d00152b3","links":"ea6fdbf5"},"Tip steel":{"Principled BSDF":"21c86f89","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"Vellus hair":{"Hair BSDF":"fc1c6bcb","Hair tone":"06a4860e","Material Output":"d00152b3","links":"f26f572d"},"Water":{"Glass BSDF":"3c877a5d","Transparent BSDF":"af80a3f9","Light Path":"f34fd115","Mix Shader":"e466a7a5","Math":"2a6905e2","Material Output":"d00152b3","links":"1ea485ff"},"Zip metal":{"Principled BSDF":"1c4c49da","Texture Coordinate":"bf27e208","Material Output":"d00152b3","links":"e8101c21"},"picture SkinColor":{"pixels":"2c51474e"},"picture SkinHeight":{"pixels":"3e76a471"},"picture SkinMask":{"pixels":"fbdef7eb"},"object Apparatus foot":{"modifier Bevel":"ed9ec54a","points":"eab94ca4","slots":"920d15d0"},"object Apparatus stand":{"modifier Bevel":"dbac4e49","points":"eb3ca9c5","slots":"920d15d0"},"object Backdrop":{"points":"25acd628","slots":"4b564802"},"object Breeches":{"modifier Armature":"de46c550","modifier Subdivision":"3bda7211","modifier Solidify":"38595297","weights":"81f15739","points":"fc0f5dcf","slots":"ddb21c74"},"object Breeches back seam":{"modifier Garment Seams":"b6563ce3","points":"da39a3ee","slots":"d234c241"},"object Breeches front seam":{"modifier Garment Seams":"a6d0ddd9","points":"da39a3ee","slots":"d234c241"},"object Breeches hem piping":{"modifier Garment Seams":"a8508cd2","points":"da39a3ee","slots":"d234c241"},"object Breeches knee seam":{"modifier Garment Seams":"7dde0efe","points":"da39a3ee","slots":"d234c241"},"object Breeches side_L seam":{"modifier Garment Seams":"788cd733","points":"da39a3ee","slots":"d234c241"},"object Breeches side_R seam":{"modifier Garment Seams":"d773844a","points":"da39a3ee","slots":"d234c241"},"object Brows":{"modifier Attach To Skin":"0266496a","points":"8dff2806","slots":"6affe2d5"},"object Bun":{"modifier Hair Strands":"8edaa2ac","modifier Bun Size":"40d71ec7","points":"5d4ca3fe","slots":"83a37983"},"object Bun core":{"modifier Bun Size":"40d71ec7","uv":"3b045d9d","points":"ef74590e","slots":"d76cad91"},"object Caruncle.L":{"modifier Inner Corner":"3eb766b6","modifier Subdivision":"3bda7211","points":"8323847d","slots":"7eb25ddc"},"object Caruncle.R":{"modifier Inner Corner":"3eb766b6","modifier Subdivision":"3bda7211","points":"ddf4aa3f","slots":"7eb25ddc"},"object Crotch strap":{"modifier Armature":"de46c550","modifier Subdivision":"3bda7211","modifier Solidify":"86681876","weights":"a3ef1b73","points":"171aa906","slots":"ddb21c74"},"object Crotch strap piping":{"modifier Garment Seams":"dad3c1a4","points":"da39a3ee","slots":"d234c241"},"object Epee bell guard":{"points":"c7034b53","slots":"b5a14579"},"object Epee blade":{"modifier Bevel":"ecee761a","points":"9e8062b8","slots":"c128641b"},"object Epee grip":{"points":"57bbfa4d","slots":"10cea034"},"object Epee guard pad":{"points":"acf521f0","slots":"62d2d05b"},"object Epee pommel":{"points":"6bece540","slots":"c128641b"},"object Epee tip":{"points":"ff54516b","slots":"dd1f6f39"},"object EyeShell.L":{"points":"07827d6e","slots":"468eede7"},"object EyeShell.R":{"points":"07827d6e","slots":"468eede7"},"object Flyaways":{"modifier Loose Strands":"9ce588ff","points":"edf8a86e","slots":"83a37983"},"object Gauntlet piping":{"modifier Garment Seams":"572b6d6d","points":"da39a3ee","slots":"d234c241"},"object Glove":{"modifier Armature":"de46c550","modifier Subdivision":"3bda7211","modifier Solidify":"53b57b84","weights":"b7130892","points":"67565192","slots":"ea1d9c1a"},"object Glove gauntlet":{"modifier Armature":"de46c550","modifier Subdivision":"3bda7211","modifier Solidify":"19556a35","weights":"d1cbf0fd","points":"059095ff","slots":"ea1d9c1a"},"object Hair":{"modifier Hair Strands":"236c780b","points":"8b8d30d2","slots":"83a37983"},"object Hairline":{"modifier Hair Strands":"8172d033","points":"b0353b18","slots":"83a37983"},"object Hall floor":{"points":"c8f89951","slots":"c390d2fc"},"object Hit lamp dark":{"points":"ef67e3c4","slots":"779e5fd1"},"object Hit lamp lit":{"points":"ef67e3c4","slots":"7dfe35fc"},"object Iris.L":{"points":"29d7e2d8","slots":"0f42ea0e"},"object Iris.R":{"points":"29d7e2d8","slots":"0f42ea0e"},"object Jacket":{"modifier Armature":"de46c550","modifier Subdivision":"3bda7211","modifier Solidify":"f28608f3","weights":"2bdc8ac8","points":"50b66ca4","slots":"ddb21c74"},"object Jacket armhole seam":{"modifier Garment Seams":"c2a9f9de","points":"da39a3ee","slots":"d234c241"},"object Jacket back seam":{"modifier Garment Seams":"b6563ce3","points":"da39a3ee","slots":"d234c241"},"object Jacket collar seam":{"modifier Garment Seams":"a53548fb","points":"da39a3ee","slots":"d234c241"},"object Jacket hem piping":{"modifier Garment Seams":"a8508cd2","points":"da39a3ee","slots":"d234c241"},"object Jacket placket":{"modifier Placket":"d596875e","points":"da39a3ee","slots":"ddb21c74"},"object Jacket side_L seam":{"modifier Garment Seams":"788cd733","points":"da39a3ee","slots":"d234c241"},"object Jacket side_R seam":{"modifier Garment Seams":"d773844a","points":"da39a3ee","slots":"d234c241"},"object Jacket sleeve_L seam":{"modifier Garment Seams":"d6f646fe","points":"da39a3ee","slots":"d234c241"},"object Jacket sleeve_R seam":{"modifier Garment Seams":"a858d458","points":"da39a3ee","slots":"d234c241"},"object Lab breeches":{"modifier Cloth":"f2159daf","weights":"9e1c79d8","points":"a30e9f36","slots":"ddb21c74"},"object Lab jacket":{"modifier Cloth":"f2159daf","weights":"22b33341","points":"67df0798","slots":"ddb21c74"},"object Lab mannequin":{"modifier Collision":"a0318479","points":"1126d729","slots":"3e125326"},"object Lashes":{"modifier Attach To Skin":"03154f11","points":"6887d085","slots":"6979f258"},"object Lower lashes":{"modifier Attach To Skin":"6d085f4a","points":"3677778b","slots":"6979f258"},"object Mask bib":{"modifier Solidify":"2a9f7720","modifier Subdivision":"3bda7211","points":"ac92cffd","slots":"1f5ca11e"},"object Mask bib piping":{"slots":"25c01f02"},"object Mask lining":{"modifier Solidify":"d75a1fc3","modifier Subdivision":"3bda7211","points":"30992abb","slots":"e7f201a5"},"object Mask mesh wires":{"modifier Mask Wire":"7f614082","points":"e1dd0972","slots":"660714c3"},"object Mask rim":{"modifier Subdivision":"3bda7211","points":"21ea3707","slots":"1f5ca11e"},"object Mask tongue":{"modifier Solidify":"b84b9eef","modifier Subdivision":"3bda7211","points":"ba9aec4a","slots":"e7f201a5"},"object Piste plate 1":{"modifier Bevel":"0d20068c","points":"c4b882ab","slots":"611140f5"},"object Piste plate 2":{"modifier Bevel":"0d20068c","points":"81f21b51","slots":"611140f5"},"object Piste plate 3":{"modifier Bevel":"0d20068c","points":"b2cdd9ec","slots":"611140f5"},"object Piste plate 4":{"modifier Bevel":"0d20068c","points":"7a21b1f4","slots":"611140f5"},"object Piste ramp L":{"modifier Bevel":"8c7f1733","points":"ba48c18a","slots":"3708dd37"},"object Piste ramp R":{"modifier Bevel":"8c7f1733","points":"8deb7aa0","slots":"3708dd37"},"object Piste ribs":{"modifier Bevel":"b64d032e","modifier Rib rows":"2d37f93a","points":"dce240c6","slots":"611140f5"},"object Pupil.L":{"points":"6c5e9cb7","slots":"8ca5bb93"},"object Pupil.R":{"points":"6c5e9cb7","slots":"8ca5bb93"},"object Scoring apparatus":{"modifier Bevel":"4970cf9e","points":"e64cd8d4","slots":"920d15d0"},"object Shoe laces.L":{"slots":"b5c85a4d"},"object Shoe laces.R":{"slots":"b5c85a4d"},"object Shoe sole.L":{"points":"d81db3dd","slots":"bee85ccd"},"object Shoe sole.R":{"points":"22d24c11","slots":"bee85ccd"},"object Shoe upper.L":{"modifier Solidify":"c5ec3204","modifier Subdivision":"3bda7211","points":"a00903b9","slots":"dc17a99b"},"object Shoe upper.R":{"modifier Solidify":"c5ec3204","modifier Subdivision":"3bda7211","points":"eb692409","slots":"dc17a99b"},"object Sideburns":{"modifier Loose Strands":"df85d6c9","points":"10103033","slots":"83a37983"},"object Skin":{"modifier Armature":"de46c550","modifier Multires":"19b1c3f2","weights":"b7199733","uv":"a3dd3633","points":"6d1550d6","slots":"001d5814"},"object Socks":{"modifier Armature":"de46c550","modifier Subdivision":"3bda7211","modifier Solidify":"06080e60","weights":"86fe7031","points":"7af2104e","slots":"89480ad4"},"object Sweat beads":{"modifier Sweat Beads":"48cbc9d6","points":"29ba00d9","slots":"0f4b4181"},"object Tear line":{"modifier Attach To Skin":"78308fb8","modifier Tear Film":"b5d705a7","points":"aaa8038d","slots":"0f4b4181"},"object Vellus":{"modifier Attach To Skin":"2373b01b","points":"282bccbe","slots":"f6af38be"},"object Zip pull":{"modifier Zip Pull Seat":"0b1d03d4","points":"569ff217","slots":"0c9ab83c"},"action Body loop":{"pose.bones[\"head\"].rotation_euler[0]":"43e5764d","pose.bones[\"head\"].rotation_euler[1]":"1d6c78d4","pose.bones[\"head\"].rotation_euler[2]":"d3098ca8","pose.bones[\"chest\"].rotation_euler[0]":"c2a13b2b","pose.bones[\"chest\"].rotation_euler[1]":"c4955006","pose.bones[\"chest\"].rotation_euler[2]":"f14f1c38","pose.bones[\"CTL_hand.R\"].rotation_quaternion[0]":"540d7d9e","pose.bones[\"CTL_hand.R\"].rotation_quaternion[1]":"455c7911","pose.bones[\"CTL_hand.R\"].rotation_quaternion[2]":"a1b0258c","pose.bones[\"CTL_hand.R\"].rotation_quaternion[3]":"3d8bd1cb"},"action Controls loop":{"[\"breath\"][0]":"f72794b3","[\"nostril_flare\"][0]":"5134bd65","[\"blink_L\"][0]":"9c837964","[\"blink_R\"][0]":"9c837964","[\"smile\"][0]":"e42aa494","[\"brow_furrow\"][0]":"b45c2bbf","[\"lower_lid\"][0]":"44097ee3"},"action Gaze loop":{"location[0]":"f9272379","location[1]":"b1137bef","location[2]":"7043cbff"}},"keys":{"Breeches/Folds":[7.3121,41.465,null],"Jacket/Folds":[7.8515,34.975,null],"Jacket/Breath":[1.0338,7.319,null],"Lab breeches/Pattern":[410.9775,435.853,0.0],"Lab jacket/Pattern":[835.0968,909.004,0.0],"Skin/ID_nose":[0.099,1.998,1.0],"Skin/ID_jaw":[0.3059,4.551,1.0],"Skin/ID_cheekbone":[0.0877,1.858,1.0],"Skin/ID_browridge":[0.0236,1.073,1.0],"Skin/ID_eyes":[0.1618,0.989,1.0],"Skin/ID_canthus":[0.0084,3.606,1.0],"Skin/ID_lips":[0.0197,0.862,1.0],"Skin/ID_asymmetry":[0.0811,0.785,1.0],"Skin/ID_lidfit":[0.0148,2.08,1.0],"Skin/ID_lidrest":[0.0524,3.588,1.0],"Skin/blink_L":[0.0929,8.975,null],"Skin/blinkArc_L":[0.0063,0.965,null],"Skin/blink_R":[0.0885,8.208,null],"Skin/blinkArc_R":[0.0043,0.831,null],"Skin/brow_raise":[0.1889,6.317,null],"Skin/brow_furrow":[0.0476,5.274,null],"Skin/smile":[0.8955,13.477,null],"Skin/lips_press":[0.1092,2.549,null],"Skin/nostril_flare":[0.0266,2.582,null],"Skin/lower_lid":[0.0724,3.467,null]},"gaze_rest":[-0.42,-2.4,1.5],"expr_mm":{"blink_L":8.35,"blink_R":7.88,"brow_raise":6.07,"brow_furrow":4.89,"smile":13.14,"lips_press":2.43,"nostril_flare":2.19,"lower_lid":3.33},"eye_r":[12.66,13.56],"strands":{"Hair":44800,"Hairline":11000,"Bun":8000,"Brows":880,"Lashes":270,"Lower lashes":92,"Vellus":8000,"Sideburns":1500},"bun_mm":108.13,"bead_verts":162,"wire_verts":118488,"fold_mm":{"Jacket":[7.852,34.975,12503.7033],"Breeches":[7.312,41.465,2515.6007]},"skin_topology":[4427,4393],"skin_zones":{"head_z":1.3654,"hand":[[0.3006,-0.1442,0.6959],[0.4211,0.0162,0.8997]]},"mannequin":3656}''')
# ------------------------------------------------------------------ helpers
def need(c, msg):
    if not c: raise Bad(msg)
def near(a, b, tol, msg): need(abs(a - b) <= tol, f'{msg}: {a:.4f}, wanted {b:.4f} +- {tol}')
def dg(): return bpy.context.evaluated_depsgraph_get()
def upd(): bpy.context.view_layer.update()
def cos(seq, n=3, attr='co'):
    a = np.empty(len(seq) * n, 'f'); seq.foreach_get(attr, a); return a.reshape(-1, n).astype(float)
def world(p, m): m = np.array(m); return p @ m[:3, :3].T + m[:3, 3]
def faces(m):
    n = len(m.polygons); v = np.empty(len(m.loops), 'i'); m.loops.foreach_get('vertex_index', v)
    if len(v) == 4 * n: return v.reshape(n, 4).tolist()
    s = np.empty(n, 'i'); m.polygons.foreach_get('loop_start', s); v = v.tolist(); s = s.tolist() + [len(v)]; return [v[s[i]:s[i + 1]] for i in range(n)]
def mesh(ob, polys=True, groups=False):
    """evaluated mesh in world space: points, faces, vertex weights"""
    e = ob.evaluated_get(dg()); m = e.to_mesh(); p = world(cos(m.vertices), e.matrix_world) if len(m.vertices) else np.zeros((0, 3)); f = faces(m) if polys else None
    gr = [{g.group: g.weight for g in v.groups} for v in m.vertices] if groups else None
    e.to_mesh_clear(); return p, f, gr
HEAVY = ('Hair', 'Hairline', 'Bun', 'Flyaways', 'Sideburns', 'Brows', 'Lashes', 'Lower lashes', 'Vellus', 'Tear line', 'Sweat beads', 'Mask mesh wires')
def only(*names):
    """keep the strand node groups asleep except the ones being measured (memory and time); None wakes all"""
    for n in HEAVY + tuple(o.name for o in O if o.name.endswith((' seam', ' piping', ' placket', ' pull')) and o.type == 'MESH'):
        for m in O[n].modifiers: m.show_viewport = names == (None,) or n in names
    upd()
def curves(ob):
    """evaluated hair curves: world points (n,3), first index and length per curve, radii"""
    e = ob.evaluated_get(dg()); d = e.data; n = len(d.curves)
    if not n: return np.zeros((0, 3)), np.zeros(1, 'i'), np.zeros(0)
    p = world(cos(d.position_data, 3, 'vector'), e.matrix_world) if len(d.points) else np.zeros((0, 3))
    off = np.empty(n + 1, 'i'); d.curve_offset_data.foreach_get('value', off); r = d.attributes.get('radius'); rr = np.zeros(len(p), 'f')
    if r is not None: r.data.foreach_get('value', rr)
    return p, off, rr
def curve_mesh(ob):
    """vertices of the mesh a node group makes from curves"""
    e = ob.evaluated_get(dg()); g = e.evaluated_geometry(); return world(cos(g.mesh.vertices), e.matrix_world) if g.mesh else np.zeros((0, 3))
def tree(p, f): return BVHTree.FromPolygons([tuple(v) for v in p], f)
def signed(t, q):
    """distance to a closed or outward-facing surface, negative inside"""
    h = t.find_nearest(Vector(q)); v = Vector(q) - h[0]; return h[3] if v.dot(h[1]) >= 0 else -h[3]
CT, GZ, RIG, SKIN = (O.get(n) for n in ('CONTROLS', 'GAZE', 'Rig', 'Skin'))
OFF = set()      # modifiers found switched off in the file
def rest_state():
    """held pose, controls at their defaults, animation off"""
    sc = bpy.context.scene
    for o in (CT, GZ, RIG):
        if o.animation_data: o.animation_data.action = None
    for k, v in EXPECT['defaults'].items(): need(k in CT, 'control missing: ' + k); CT[k] = v
    for n, q in EXPECT['pose'].items():
        b = RIG.pose.bones[n]; b.location = q[0]
        if b.rotation_mode == 'QUATERNION': b.rotation_quaternion = q[1]
        else: b.rotation_euler = q[1]
    GZ.location = EXPECT['gaze_rest']; CT.update_tag(); RIG.update_tag(); upd()
def setp(**k):
    for a, b in k.items(): CT[a] = b
    CT.update_tag(); upd()
def reset(): setp(**EXPECT['defaults'])
def bone(n): return RIG.matrix_world @ RIG.pose.bones[n].matrix
def eye_axis(e):
    """real geometry: from the rotation centre to the middle of the iris disc"""
    c = bone('eye.' + e).translation; p, _, _ = mesh(O['Iris.' + e], False); v = Vector(p.mean(0)) - c; return c, v.normalized()
def eye_local(v):
    """direction in the head's own axes -> horizontal (to her left +) and vertical angle in degrees"""
    R = RIG.data.bones['head'].matrix_local.to_3x3(); w = R @ (bone('head').to_3x3().inverted() @ v); return math.degrees(math.atan2(w.x, -w.y)), math.degrees(math.asin(max(-1, min(1, w.z))))
def head_dir(h, v):
    a, b = math.radians(h), math.radians(v); w = Vector((math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b))); R = RIG.data.bones['head'].matrix_local.to_3x3(); return bone('head').to_3x3() @ (R.inverted() @ w)
# ------------------------------------------------------------------ file
@check
def scene_setup():
    sc = D.scenes.get('The Fifteenth Touch'); need(sc, 'main scene missing'); need('Drape Lab' in D.scenes, 'Drape Lab scene missing')
    r = sc.render; need(r.fps == FPS and abs(r.fps_base - 1) < 1e-6, f'frame rate {r.fps}/{r.fps_base}, wanted {FPS}'); need((sc.frame_start, sc.frame_end) == (1, FRAMES), f'frame range {sc.frame_start}-{sc.frame_end}'); need(sc.frame_step == 1, 'frame step')
    need(r.engine == 'CYCLES', 'engine ' + r.engine); need(sc.camera and sc.camera.name == EXPECT['camera'], 'scene camera changed'); 
    for q in D.scenes: u = q.unit_settings; need(u.system == 'METRIC' and abs(u.scale_length - 1) < 1e-6, f'{q.name}: units {u.system} x {u.scale_length:g}, wanted METRIC x 1')
    return {'fps': r.fps, 'frames': FRAMES, 'units': 'metric, 1 unit = 1 m'}
@check
def lighting():
    """every lamp, camera, the world and the exposure as delivered"""
    got = lamps(); want = EXPECT['lamps']; need(set(got) == set(want), f'lamps {sorted(set(got) ^ set(want))}')
    for n, w in want.items():
        for k, v in w.items(): g = got[n][k]; same = max(abs(x - y) for x, y in zip(g, v)) <= 1e-3 * max(1, *map(abs, v)) if isinstance(v, list) else g == v; need(same, f'{n}: {k} is {g}, wanted {v}')
    c = sum(k.startswith('camera ') for k in got); return {'lamps': len(got) - 1 - c, 'cameras': c}
def lamps():
    out = {}; f = lambda *v: [round(float(x), 5) for x in v]
    for o in O:
        if o.type == 'LIGHT': d = o.data; out[o.name] = {'type': d.type, 'energy_W': f(d.energy), 'colour': f(*d.color), 'size': f(getattr(d, 'size', 0), getattr(d, 'size_y', 0)), 'renders': not o.hide_render, 'place': f(*[x for r in o.matrix_world for x in r])}
    sc = D.scenes['The Fifteenth Touch']; bg = [n for n in sc.world.node_tree.nodes if n.type == 'BACKGROUND'][0]; v = sc.view_settings; out['world'] = {'strength': f(bg.inputs[1].default_value), 'exposure': f(v.exposure, v.gamma), 'view': [v.view_transform, v.look] == ['AgX', 'AgX - Medium High Contrast']}
    for o in O:
        if o.type == 'CAMERA': c = o.data; out['camera ' + o.name] = {'lens': f(c.lens, c.sensor_width, c.shift_x, c.shift_y), 'focus': f(c.dof.use_dof, c.dof.focus_distance, c.dof.aperture_fstop), 'place': f(*[x for r in o.matrix_world for x in r])}
    for m in D.materials:
        for n in m.node_tree.nodes if m.node_tree else ():
            if n.type == 'EMISSION': out['emitter ' + m.name] = {'strength': f(n.inputs[1].default_value), 'colour': f(*n.inputs[0].default_value)}
    return out
@check
def materials():
    """every material value, node link, packed picture, material slot, modifier setting, base mesh, weight, UV and key frame as delivered; values that a control drives are left out"""
    got = surfaces(); want = EXPECT['surfaces']; need(set(got) == set(want), f'materials or pictures differ: {sorted(set(got) ^ set(want))}')
    for m, w in want.items():
        for n in sorted(set(w) | set(got[m])): need(got[m].get(n) == w.get(n), f'{m}: {n} is not as delivered')
    mats = [k for k in got if not k.startswith(('picture ', 'object ', 'action '))]; return {'materials': len(mats), 'nodes': sum(len(got[k]) - 1 for k in mats), 'pictures': sum(k.startswith('picture ') for k in got), 'modifiers': sum(n.startswith('modifier ') for k, v in got.items() if k.startswith('object ') for n in v), 'curves': sum(len(v) for k, v in got.items() if k.startswith('action '))}
def short(x): return hashlib.sha1(x if isinstance(x, bytes) else json.dumps(x).encode()).hexdigest()[:8]
def surfaces():
    out = {}; num = lambda v: [float(f'{x:.5g}') for x in v] if hasattr(v, '__len__') and not isinstance(v, str) else float(f'{v:.5g}') if isinstance(v, float) else str(v)
    for m in D.materials:
        t = m.node_tree
        if not t: continue
        dr = {f.data_path for f in t.animation_data.drivers} if t.animation_data else set(); r = {}
        for n in t.nodes:
            v = [n.bl_idname, n.mute] + [[i.identifier, num(i.default_value)] for i in n.inputs if hasattr(i, 'default_value') and not i.is_linked and i.path_from_id('default_value') not in dr]
            if n.type in ('VALUE', 'RGB') and n.outputs[0].path_from_id('default_value') not in dr: v.append(num(n.outputs[0].default_value))
            v += [str(getattr(n, k)) for k in ('operation', 'blend_type', 'data_type', 'attribute_name', 'interpolation', 'clamp_factor') if hasattr(n, k)]
            if getattr(n, 'color_ramp', None): v += [[num(e.position), num(e.color)] for e in n.color_ramp.elements]
            r[n.name] = short(v)
        r['links'] = short(sorted([l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier] for l in t.links)); out[m.name] = r
    for i in D.images:
        if i.packed_file: out['picture ' + i.name] = {'pixels': short(bytes(i.packed_file.data))}
    for o in O:
        dr = {f.data_path for f in o.animation_data.drivers} if o.animation_data else set(); r = {}
        for md in o.modifiers:
            pre = f'modifiers["{md.name}"]'; v = [md.type]
            v += [[p.identifier, num(getattr(md, p.identifier))] for p in md.bl_rna.properties if p.type in ('FLOAT', 'INT', 'BOOLEAN', 'ENUM') and not p.is_readonly and not p.is_enum_flag and not p.identifier.startswith(('show_', 'is_', 'use_pin')) and f'{pre}.{p.identifier}' not in dr]
            v += [[k, num(md[k]) if not isinstance(md[k], bpy.types.ID) else md[k].name] for k in (sorted(md.keys()) if md.type == 'NODES' else ()) if f'{pre}["{k}"]' not in dr and not hasattr(md[k], 'keys')]
            r['modifier ' + md.name] = short(v)
        if o.type == 'MESH' and o.vertex_groups: r['weights'] = short([[[g.group, round(g.weight, 4)] for g in v.groups] for v in o.data.vertices])
        if o.type == 'MESH' and o.data.uv_layers: r['uv'] = short(np.round(cos(o.data.uv_layers.active.data, 2, 'uv'), 5).tobytes())
        if o.type == 'MESH': r['points'] = short(np.round(cos(o.data.vertices), 5).tobytes())
        if o.type == 'CURVES' and len(o.data.points): r['points'] = short(np.round(cos(o.data.position_data, 3, 'vector'), 5).tobytes())
        if o.material_slots: r['slots'] = short([x.material.name if x.material else '' for x in o.material_slots])
        if r: out['object ' + o.name] = r
    for a in D.actions: out['action ' + a.name] = {f'{c.data_path}[{c.array_index}]': short([num(x) for k in c.keyframe_points for x in (k.co, k.handle_left, k.handle_right)]) for c in a.fcurves}
    return out
@check
def shape_keys():
    """how far every shape key moves its mesh, and the value of the keys that no control drives (face shape, fit of the lids)"""
    got = key_table(); want = EXPECT['keys']; need(set(got) == set(want), f'shape keys differ: {sorted(set(got) ^ set(want))}')
    for k, (mean, top, val) in want.items():
        g = got[k]; near(g[0], mean, .002, k + ' mean move, mm'); near(g[1], top, .01, k + ' largest move, mm'); need((g[2] is None) == (val is None), k + ' driver added or removed')
        if val is not None: near(g[2], val, 1e-4, k + ' value')
    return {'keys': len(got), 'set_by_hand': sum(v[2] is not None for v in got.values())}
def key_table():
    out = {}
    for o in O:
        ks = getattr(o.data, 'shape_keys', None) if o.data else None
        if not ks: continue
        dr = {f.data_path for f in ks.animation_data.drivers} if ks.animation_data else set()
        for k in ks.key_blocks[1:]:
            d = np.linalg.norm(cos(k.data) - cos(k.relative_key.data), axis=1) * 1000; out[o.name + '/' + k.name] = [round(float(d.mean()), 4), round(float(d.max()), 3), None if k.path_from_id('value') in dr else round(k.value, 5)]
    return out
@check
def inventory():
    """object list, modifiers by type, constraints, drivers and bones against fixed numbers"""
    got = census(); bad = {k: (got[k], EXPECT['census'][k]) for k in EXPECT['census'] if got[k] != EXPECT['census'][k]}
    miss = sorted(set(EXPECT['objects']) - set(o.name for o in O)); extra = sorted(set(o.name for o in O) - set(EXPECT['objects'])); need(not miss and not extra, f'objects missing {miss} extra {extra}'); need(not bad, f'counts differ (got, wanted): {bad}')
    for o in O:
        for m in o.modifiers: need(m.show_render and (o.name, m.name) not in OFF, f'{o.name}: modifier {m.name} switched off')
    for b in RIG.pose.bones:
        for c in b.constraints: need(not c.mute and c.influence == 1 and c.is_valid, f'{b.name}: constraint {c.name} off or broken')
    return {k: (v if not isinstance(v, dict) else sum(v.values())) for k, v in got.items()}
def census():
    mods = collections.Counter(m.type for o in O for m in o.modifiers); cons = collections.Counter(c.type for b in RIG.pose.bones for c in b.constraints); dr = 0
    for o in list(O) + list(D.shape_keys) + [m.node_tree for m in D.materials]:
        if o.animation_data: dr += len(o.animation_data.drivers)
    return {'modifiers': dict(mods), 'constraints': dict(cons), 'drivers': dr, 'bones': len(RIG.data.bones), 'deform_bones': sum(b.use_deform for b in RIG.data.bones), 'materials': len(D.materials), 'node_groups': len(D.node_groups), 'actions': len(D.actions), 'shape_keys': sum(len(k.key_blocks) for k in D.shape_keys), 'images': len([i for i in D.images if i.source == 'FILE']), 'cameras': len(D.cameras), 'lights': len(D.lights), 'collections': len(D.collections)}
@check
def visibility():
    """nothing is switched off for render or viewport"""
    bad = [o.name for o in O if o.hide_render or o.hide_viewport or o.hide_get(view_layer=[s for s in D.scenes if o.name in s.objects][0].view_layers[0])]
    need(not bad, f'hidden: {bad}'); bad = [c.name for c in D.collections if c.hide_render or c.hide_viewport]; need(not bad, f'hidden collections: {bad}')
    def walk(l):
        yield l
        for c in l.children: yield from walk(c)
    for s in D.scenes:
        for vl in s.view_layers:
            bad = [l.name for l in walk(vl.layer_collection) if l.exclude or l.hide_viewport or l.holdout or l.indirect_only]; need(not bad, f'{s.name}: layer collections off: {bad}')
    return {'objects': len(O)}
@check
def clean_file():
    """textures packed, no libraries, no outside paths, no orphan data, every material used"""
    need(not D.libraries, 'linked libraries')
    for i in D.images:
        if i.source == 'FILE': need(i.packed_file and i.size[0] > 0, f'image {i.name} not packed'); need(i.filepath.startswith('//'), f'image {i.name} has an outside path')
    orph = [f'{t}:{x.name}' for t in ('meshes', 'curves', 'hair_curves', 'materials', 'images', 'node_groups', 'actions', 'armatures', 'cameras', 'lights', 'textures', 'collections', 'objects', 'worlds') for x in getattr(D, t) if x.users == 0]; need(not orph, f'unused data: {orph}')
    empty = [o.name for o in O if o.type in ('MESH', 'CURVES', 'CURVE') and (not o.material_slots or any(s.material is None for s in o.material_slots))]; need(not empty, f'no material: {empty}'); return {'images_packed': sum(1 for i in D.images if i.packed_file)}
@check
def mesh_quality():
    """no edge shared by more than two faces, no neighbouring faces that wind against each other, no zero-area faces, closed parts face outwards"""
    n = 0
    for o in O:
        if o.type != 'MESH' or not len(o.data.polygons): continue
        d = o.data; seen = {}; cnt = collections.Counter()
        for p in d.polygons:
            v = p.vertices; k = len(v)
            for i in range(k):
                a, b = v[i], v[(i + 1) % k]; need((a, b) not in seen, f'{o.name}: flipped or doubled face at edge {a}-{b}'); seen[(a, b)] = 1; cnt[(min(a, b), max(a, b))] += 1
        need(max(cnt.values()) <= 2, f'{o.name}: non-manifold edge'); need(min(p.area for p in d.polygons) > 1e-13, f'{o.name}: zero-area face'); used = set(v for e in cnt for v in e); need(len(used) == len(d.vertices), f'{o.name}: loose vertices')
        if min(cnt.values()) == 2:
            p = cos(d.vertices); vol = sum(float(np.dot(p[f.vertices[0]], np.cross(p[f.vertices[i]], p[f.vertices[i + 1]]))) for f in d.polygons for i in range(1, len(f.vertices) - 1)); need(vol > 0, f'{o.name}: normals point inwards')
        n += 1
    return {'meshes': n}
@check
def layout():
    """every part sits where it was delivered: centre of each evaluated object at frame 1"""
    only(None); sc = bpy.context.scene; sc.frame_set(1); worst = (0, '')
    for n, c in EXPECT['layout'].items():
        q = centre(O[n]); d = float(np.linalg.norm(np.array(q) - np.array(c))) * 1000; worst = max(worst, (d, n))
    need(worst[0] <= .5, f'{worst[1]} is {worst[0]:.2f} mm away from its place'); return {'worst_mm': round(worst[0], 3), 'part': worst[1]}
def centre(o):
    if o.type == 'MESH': p, _, _ = mesh(o, False); return ((p.max(0) + p.min(0)) / 2).tolist() if len(p) else [0, 0, 0]
    if o.type == 'CURVES':
        p, _, _ = curves(o)
        if not len(p): p = curve_mesh(o)
        return ((p.max(0) + p.min(0)) / 2).tolist() if len(p) else [0, 0, 0]
    return list(o.evaluated_get(dg()).matrix_world.translation)
# ------------------------------------------------------------------ controls
def driven():
    """evaluated value of everything the panel drives"""
    g = dg(); out = {}
    for k in D.shape_keys:
        e = k.evaluated_get(g); owner = k.user.name
        for b in e.key_blocks[1:]:
            if owner in ('Skin', 'Jacket', 'Breeches') and not b.name.startswith('ID_'): out[f'{owner}/{b.name}'] = b.value
    for o in O:
        if o.animation_data:
            for f in o.animation_data.drivers:
                if f.data_path.startswith('modifiers'): m = o.evaluated_get(g).modifiers[f.data_path.split('"')[1]]; out[f'{o.name}/{m.name}'] = float(m[f.data_path.split('"')[3]])
    for m in D.materials:
        t = m.node_tree
        if t.animation_data:
            for f in t.animation_data.drivers: n = f.data_path.split('"')[1]; out[f'{m.name}/{n}'] = t.evaluated_get(g).nodes[n].outputs[0].default_value
    for s in 'LR': out['clavicle.' + s] = RIG.evaluated_get(g).pose.bones['clavicle.' + s].rotation_euler[2]
    return out
@check
def controls_map():
    """move one control at a time: exactly the listed channels answer, by the listed amount"""
    rest_state(); base = driven(); zero = {k: 0. for k in ('blink_L', 'blink_R', 'brow_raise', 'brow_furrow', 'smile', 'lips_press', 'nostril_flare', 'lower_lid', 'breath')}
    lin = lambda k: {f'Skin/{k}': lambda a: a}
    M = {'blink_L': {'Skin/blink_L': lambda a: a, 'Skin/blinkArc_L': lambda a: 4 * a * (1 - a)}, 'blink_R': {'Skin/blink_R': lambda a: a, 'Skin/blinkArc_R': lambda a: 4 * a * (1 - a)}, **{k: lin(k) for k in ('brow_raise', 'brow_furrow', 'smile', 'lips_press', 'nostril_flare', 'lower_lid')},
         'breath': {'Jacket/Breath': lambda a: a, 'clavicle.L': lambda a: base['clavicle.L'] + .030 * a, 'clavicle.R': lambda a: base['clavicle.R'] - .030 * a}, 'flyaway_amount': {'Flyaways/Loose Strands': lambda a: a}, 'hair_tone': {'Hair/Hair tone': lambda a: a, 'Brow hair/Hair tone': lambda a: min(1, a + .10)},
         'sweat': {'Sweat beads/Sweat Beads': lambda a: a, 'Skin/Sweat amount': lambda a: a}, 'bun_size': {'Bun/Bun Size': lambda a: a, 'Bun core/Bun Size': lambda a: a}, 'fold_strength': {'Jacket/Folds': lambda a: a, 'Breeches/Folds': lambda a: a}, 'mask_wire_mm': {'Mask mesh wires/Mask Wire': lambda a: a / 1000}}
    need(set(M) == set(EXPECT['defaults']), 'panel properties differ from the list')
    for k, val in (('blink_L', .3), ('blink_R', .7), ('brow_raise', .4), ('brow_furrow', .6), ('smile', .55), ('lips_press', .45), ('nostril_flare', .35), ('lower_lid', .65), ('breath', .8), ('flyaway_amount', 1.7), ('hair_tone', .4), ('sweat', .25), ('bun_size', .7), ('fold_strength', .5), ('mask_wire_mm', 1.6)):
        reset(); setp(**{k: val}); now = driven(); ch = {c for c in now if abs(now[c] - base[c]) > 1e-6}; need(ch == set(M[k]), f'{k} moved {sorted(ch)}, wanted {sorted(M[k])}')
        for c, fn in M[k].items(): near(now[c], fn(val), 1e-5, f'{k} -> {c}')
    reset(); return {'controls': len(M), 'channels': len(base)}
@check
def expressions():
    """each expression moves the right part of the real face by a visible amount and leaves the rest alone"""
    rest_state(); p0, _, _ = mesh(SKIN, False); H = np.array(bone('head') @ RIG.data.bones['head'].matrix_local.inverted()); inv = np.linalg.inv(H); q0 = world(p0, inv); out = {}
    zone = {'blink_L': ((.033, 1.536), .020), 'blink_R': ((-.033, 1.536), .020), 'brow_raise': ((0, 1.562), .060), 'brow_furrow': ((0, 1.556), .040), 'smile': ((0, 1.476), .060), 'lips_press': ((0, 1.466), .032), 'nostril_flare': ((0, 1.4935), .026), 'lower_lid': ((0, 1.520), .055)}
    for k, ((x, z), r) in zone.items():
        setp(**{k: 1.}); q = world(mesh(SKIN, False)[0], inv); d = q - q0; m = np.linalg.norm(d, axis=1) * 1000; i = int(m.argmax()); need(m[i] >= EXPECT['expr_mm'][k] * .8, f'{k} moves only {m[i]:.2f} mm'); w = m ** 2; c = (q0 * w[:, None]).sum(0) / w.sum(); need(math.hypot(c[0] - x, c[2] - z) < r * .6, f'{k} moves the wrong place {c.round(3).tolist()}'); far = np.hypot(q0[:, 0] - x, q0[:, 2] - z) > r * 1.7; need(m[far].max() < .6, f'{k} leaks {m[far].max():.2f} mm'); out[k] = round(float(m[i]), 2); setp(**{k: 0.})
        if k == 'smile':
            for s in (1, -1): s_ = (np.abs(q0[:, 0] - s * .028) < .006) & (np.abs(q0[:, 2] - 1.467) < .005) & (q0[:, 1] < -.08); need(d[s_, 2].mean() > .0010, 'mouth corners do not rise')
        if k == 'brow_raise': need(d[i, 2] > 0, 'brows go down')
    return out
# ------------------------------------------------------------------ eyes
@check
def gaze():
    """both eyes look at the target; past the range each eye stops at its own limit"""
    rest_state(); sc_ = {}; worst = 0; mid = (bone('eye.L').translation + bone('eye.R').translation) / 2
    for h, v, dist in ((0, 0, 3), (18, 6, 1.2), (-21, -9, 2.), (25, -14, 4.), (-25, 14, .9), (4, 0, .5)):
        GZ.location = mid + head_dir(h, v) * dist; upd()
        for e in 'LR': c, a = eye_axis(e); ang = math.degrees(a.angle(GZ.matrix_world.translation - c)); worst = max(worst, ang); need(ang <= .6, f'eye {e} is {ang:.2f} deg off the target at {h},{v}')
    for h, v, wh, wv in ((70, 0, 32, None), (-70, 0, -32, None), (0, 60, None, 22), (0, -60, None, -22)):
        GZ.location = mid + head_dir(h, v) * 3; upd()
        for e in 'LR':
            a = eye_local(eye_axis(e)[1])
            if wh is not None: near(a[0], wh, .8, f'eye {e} horizontal limit')
            else: near(a[1], wv, .8, f'eye {e} vertical limit')
    for e in 'LR':       # the ball stays on its rotation centre and inside its own lids
        p, _, _ = mesh(O['EyeShell.' + e], False); d = np.linalg.norm(p - np.array(bone('eye.' + e).translation), axis=1); need(abs(d.min() * 1000 - EXPECT['eye_r'][0]) < .05 and abs(d.max() * 1000 - EXPECT['eye_r'][1]) < .05, f'eyeball {e} off its centre: {d.min()*1000:.2f}-{d.max()*1000:.2f} mm')
    GZ.location = EXPECT['gaze_rest']; upd(); return {'worst_deg': round(worst, 3), 'limits_deg': [32, 22]}
def lid(e, ob=None):
    """opening (mm) and least clearance (mm) of the lids against the real eyeball"""
    sp, sf, _ = mesh(SKIN); C = bone('eye.' + e).translation; H = bone('head').to_3x3() @ RIG.data.bones['head'].matrix_local.to_3x3().inverted(); c = np.array(C); d = np.linalg.norm(sp - c, axis=1); loc = (sp - c) @ np.array(H)
    ep, ef, _ = mesh(O['EyeShell.' + e]); et = tree(ep, ef); k = np.where((d < .0185) & (loc[:, 1] < -.35 * .01266))[0]; clear = 9.
    for i in k:
        v = Vector((sp[i] - c) / d[i]); h = et.ray_cast(C + v * .02, -v, .02); clear = min(clear, (d[i] - (.02 - h[3])) * 1000)
    keep = d < .03; ff = [f for f in sf if all(keep[i] for i in f)]; t = tree(sp, ff); R = .01266; gap = 0.
    for x in np.arange(-.0125, .0126, .0005):
        q = math.sqrt(R * R - x * x); run = best = 0
        for a in np.arange(-60, 60.1, .25):
            r = math.radians(a); free = t.ray_cast(C, H @ Vector((x, -q * math.cos(r), q * math.sin(r))).normalized(), .03)[0] is None; run = run + 1 if free else 0; best = max(best, run)
        gap = max(gap, math.radians(best * .25) * R * 1000)
    return gap, clear
@check
def blink():
    """closed means closed, and the lids slide over the eyeball on the whole way"""
    rest_state(); md = SKIN.modifiers['Multires']; old = md.levels; md.levels = md.total_levels; mid = (bone('eye.L').translation + bone('eye.R').translation) / 2; GZ.location = mid + head_dir(0, 0) * 3; upd(); out = {}
    for e in 'LR':
        cl = []
        for b in (0, .25, .5, .75, 1): setp(**{'blink_' + e: b}); g, c = lid(e); cl.append(c); gap = g; out.setdefault('open_mm_' + e, round(g, 2))
        need(gap <= .4, f'eye {e}: {gap:.2f} mm open at blink 1'); need(min(cl) >= -.02, f'eye {e}: lid {-min(cl):.3f} mm inside the eyeball'); need(out['open_mm_' + e] > 5, f'eye {e} does not open'); out['closed_gap_mm_' + e] = round(gap, 3); out['least_clearance_mm_' + e] = round(min(cl), 3); setp(**{'blink_' + e: 0.})
    md.levels = old; GZ.location = EXPECT['gaze_rest']; upd(); return out
@check
def inner_corner():
    """no opening between lids, caruncle and eyeball at the nose side, seen from nine directions; nothing red left outside when the eye is shut"""
    rest_state(); md = SKIN.modifiers['Multires']; old = md.levels; md.levels = md.total_levels; mid = (bone('eye.L').translation + bone('eye.R').translation) / 2; out = {'rays': 0, 'holes': 0, 'red_when_shut': 0}; bad = []
    for gx in (-25, 0, 25):
        GZ.location = mid + head_dir(gx, 0) * 3; upd()
        for b in (0., .5, 1.):
            setp(blink_L=b, blink_R=b); sp, sf, _ = mesh(SKIN)
            for e, s in (('L', 1), ('R', -1)):
                C = np.array(bone('eye.' + e).translation); H = np.array(bone('head').to_3x3() @ RIG.data.bones['head'].matrix_local.to_3x3().inverted()); keep = np.linalg.norm(sp - C, axis=1) < .034; P = [(sp - C) @ H]; F = [[f for f in sf if all(keep[i] for i in f)]]; who = [0] * len(F[0]); n0 = len(sp)
                for k, nm in ((1, 'EyeShell.'), (2, 'Caruncle.')):
                    p, f, _ = mesh(O[nm + e])
                    if k == 2: m_ = O[nm + e].evaluated_get(dg()).to_mesh(); sw = np.empty(len(m_.vertices), 'f'); m_.attributes['swell'].data.foreach_get('value', sw); pink = [sw[q[0]] > .2 for q in f]
                    P.append((p - C) @ H); F.append([[i + n0 for i in q] for q in f]); who += [k] * len(f); n0 += len(p)
                t = tree(np.concatenate(P), F[0] + F[1] + F[2]); hole = red = 0
                for yaw, pit in ((0, 0), (-25, 0), (25, 0), (-45, 0), (45, 0), (0, 15), (0, -15), (-25, 12), (25, -12)):
                    a, c = math.radians(yaw), math.radians(pit); d = Vector((-math.sin(a) * math.cos(c), math.cos(a) * math.cos(c), -math.sin(c))); u = Vector((math.cos(a), math.sin(a), 0)); w = u.cross(d)
                    for i in np.arange(-.0010, .0051, .0003):
                        for j in np.arange(-.0042, .0043, .0003):
                            q = Vector((-s * (.0103 - i), -.0085, -.0010)) + w * j - d * .02; h = t.ray_cast(q, d, .06); out['rays'] += 1
                            if h[0] is None or (who[h[2]] == 0 and h[0].y > -.0045): hole += 1
                            elif who[h[2]] == 2 and b == 1. and pink[h[2] - len(who) + len(pink)]: red += 1
                out['holes'] += hole; out['red_when_shut'] += red
                if hole: bad.append(f'eye {e}: {hole} rays fall through at gaze {gx}, blink {b:g}')
                if red: bad.append(f'eye {e}: caruncle shows on {red} rays with the eye shut, gaze {gx}')
    md.levels = old; reset(); GZ.location = EXPECT['gaze_rest']; upd(); need(not bad, '; '.join(bad[:4])); return out
# ------------------------------------------------------------------ hair
def roots(n, k=260):
    p, off, _ = curves(O[n]); i = off[:-1]; s = np.linspace(0, len(i) - 1, min(k, len(i))).astype(int); return p[i[s]]
@check
def head_turn():
    """head +20 deg: hair roots, brows, lashes and eyeballs keep their place on the skin"""
    only('Hair', 'Hairline', 'Flyaways', 'Sideburns', 'Brows', 'Lashes', 'Lower lashes', 'Vellus'); rest_state(); names = ('Hair', 'Hairline', 'Flyaways', 'Sideburns', 'Brows', 'Lashes', 'Lower lashes', 'Vellus'); pb = RIG.pose.bones['head']
    def frame():
        p, f, _ = mesh(SKIN); t = tree(p, f); M = bone('head').inverted(); return {n: [(M @ Vector(q), signed(t, q)) for q in roots(n)] for n in names}, {e: M @ bone('eye.' + e).translation for e in 'LR'}, bone('head').to_3x3()
    A, ea, ra = frame(); old = pb.rotation_euler.copy(); pb.rotation_euler.y += math.radians(20); upd(); B, eb, rb = frame(); pb.rotation_euler = old; upd(); turn = math.degrees((ra.inverted() @ rb).to_quaternion().angle); near(turn, 20, .3, 'head turn'); out = {}
    for n in names:
        s = max(abs(a[1] - b[1]) for a, b in zip(A[n], B[n])) * 1000; mv = max((a[0] - b[0]).length for a, b in zip(A[n], B[n])) * 1000; out[n] = round(s, 3); need(s <= .5, f'{n}: roots leave the skin by {s:.2f} mm'); need(mv <= .5 or n == 'Vellus', f'{n}: slips {mv:.2f} mm on the head')
    for e in 'LR': need((ea[e] - eb[e]).length < 1e-5, f'eye {e} left the head')
    return out
@check
def hair_controls():
    """count the strands, measure the bun and the tone"""
    only('Flyaways'); rest_state(); out = {}
    for a, w in ((1., 700), (2., 1400), (0., 0), (3., 2100)): setp(flyaway_amount=a); n = len(O['Flyaways'].evaluated_get(dg()).data.curves); need(n == w, f'flyaway_amount {a}: {n} strands, wanted {w}'); out[f'flyaways_{a:g}'] = n
    only('Bun'); reset(); ref = {}
    for b in (1., .7, 1.3):
        setp(bun_size=b)
        for n in ('Bun', 'Bun core'):
            p = curves(O[n])[0] if n == 'Bun' else mesh(O[n], False)[0]; s = float(np.linalg.norm(p.max(0) - p.min(0))) * 1000; ref.setdefault(n, s); near(s / ref[n], b, .01, f'bun_size {b}: {n}'); out[f'{n}_{b:g}_mm'] = round(s, 1)
    only('Hair', 'Hairline', 'Bun', 'Brows', 'Lashes', 'Lower lashes', 'Vellus', 'Sideburns'); reset(); need(abs(out['Bun_1_mm'] - EXPECT['bun_mm']) < 1.5, 'bun size changed'); n = {k: len(O[k].evaluated_get(dg()).data.curves) for k in ('Hair', 'Hairline', 'Bun', 'Brows', 'Lashes', 'Lower lashes', 'Vellus', 'Sideburns')}; need(n == EXPECT['strands'], f'strands {n}'); out['scalp_strands'] = n['Hair']
    p, off, r = curves(O['Hair']); need(r[off[:-1]].mean() > 1.5 * r[off[1:] - 1].mean() > 0, 'strands do not taper'); out['bun_core_covered'] = True; return out
@check
def sweat():
    """bead count follows the control, beads sit on the skin"""
    only('Sweat beads'); rest_state(); out = {}
    for a, w in ((1., 330), (.5, 165), (0., 0), (1.5, 495)):
        setp(sweat=a); p, _, _ = mesh(O['Sweat beads'], False); need(len(p) == w * EXPECT['bead_verts'], f'sweat {a}: {len(p)/EXPECT["bead_verts"]:.1f} beads, wanted {w}'); out[f'beads_{a:g}'] = w
    reset(); p, _, _ = mesh(O['Sweat beads'], False); sp, sf, _ = mesh(SKIN); t = tree(sp, sf); c = p.reshape(330, -1, 3).mean(1); m = max(abs(signed(t, q)) for q in c) * 1000; need(m < .35, f'bead {m:.2f} mm off the skin'); out['off_skin_mm'] = round(m, 3); return out
# ------------------------------------------------------------------ hands, props
FING = ('index', 'middle', 'ring', 'little')
def finger_gap(hand, sg, targets):
    p, f, gr = mesh(O[hand], True, True); names = [g.name for g in O[hand].vertex_groups]; out = {}
    for fn in ('thumb',) + FING:
        ids = {i for i, n in enumerate(names) if n.endswith(sg) and (n.startswith('f_' + fn) or (fn == 'thumb' and n.startswith('thumb')))}; k = [i for i, w in enumerate(gr) if sum(w.get(j, 0) for j in ids) > .6]; need(k, f'no {fn} on {hand}'); out[fn] = min(signed(t, p[i]) for t in targets for i in k) * 1000
    return out
@check
def hands_on_props():
    """each finger touches: sword grip on the right, mask rim on the left; same through the loop"""
    sc = bpy.context.scene; res = {}; worst = [9., -9.]
    for fr in (1, 34, 67, 100):
        sc.frame_set(fr)
        for hand, sg, tg in (('Glove', '.R', GRIP), ('Skin', '.L', RIM)):
            T = [tree(*mesh(O[n])[:2]) for n in tg]; g = finger_gap(hand, sg, T)
            for k, v in g.items(): need(-2.5 <= v <= 1.0, f'frame {fr} {hand} {k}: {v:.2f} mm from {tg[0]}'); worst = [min(worst[0], v), max(worst[1], v)]
            if fr == 1: res[hand] = {k: round(v, 2) for k, v in g.items()}
    res['range_mm'] = [round(x, 2) for x in worst]; return res
GRIP = ('Epee grip',); RIM = ('Mask rim',)
@check
def wrist_turn():
    """turn each hand control by 15 degrees: the sword and the mask go with the hand and the fingers stay on them"""
    rest_state(); out = {}
    for c, hb, prop, hand, sg, tg in (('CTL_hand.R', 'hand.R', 'Epee', 'Glove', '.R', GRIP), ('CTL_hand.L', 'hand.L', 'Mask', 'Skin', '.L', RIM)):
        need(O[prop].parent == RIG and O[prop].parent_type == 'BONE' and O[prop].parent_bone == hb, f'{prop} hangs on {O[prop].parent_bone or O[prop].parent}, wanted bone {hb}')
        b = RIG.pose.bones[c]; keep = b.matrix.copy(); rel = lambda: bone(hb).inverted() @ O[prop].evaluated_get(dg()).matrix_world; r0 = rel(); h0 = bone(hb).copy(); out[prop] = {}
        for ax in 'XZ':
            t = b.matrix.translation.copy(); b.matrix = Matrix.Translation(t) @ Matrix.Rotation(math.radians(15), 4, ax) @ Matrix.Translation(-t) @ keep; upd(); turned = math.degrees((h0.to_3x3().inverted() @ bone(hb).to_3x3()).to_quaternion().angle); near(turned, 15, .5, f'{hb} turn about {ax}')
            r1 = rel(); slip = (r1.translation - r0.translation).length * 1000; tw = math.degrees((r0.to_3x3().inverted() @ r1.to_3x3()).to_quaternion().angle); need(slip < .1 and tw < .1, f'{prop} does not follow the hand: {slip:.1f} mm, {tw:.1f} deg')
            g = finger_gap(hand, sg, [tree(*mesh(O[n])[:2]) for n in tg]); bad = {k: round(v, 2) for k, v in g.items() if not -2.5 <= v <= 1.0}; need(not bad, f'{hand}: fingers off {tg[0]} after the turn {bad}'); out[prop][ax] = [round(min(g.values()), 2), round(max(g.values()), 2)]; b.matrix = keep; upd()
    return out
def depth(a, b):
    """deepest point of a below the outer surface of b, mm (0 = clear). A cloth shell is measured from its middle layer
    outwards, so a part that passes through both faces of the shell is still inside"""
    pa = mesh(O[a], False)[0] if isinstance(a, str) else a; sh = [m for m in O[b].modifiers if m.type == 'SOLIDIFY' and m.offset > .5]; th = sum(m.thickness for m in sh)
    for m in sh: m.show_viewport = False
    upd(); pb_, fb, _ = mesh(O[b])
    for m in sh: m.show_viewport = True
    cn = collections.Counter((min(q), max(q)) for x in fb for q in zip(x, x[1:] + x[:1])); rimv = {v for q, c in cn.items() if c == 1 for v in q}; lo, hi = pb_.min(0) - .004, pb_.max(0) + .004; k = np.where(((pa > lo) & (pa < hi)).all(1))[0]; t = tree(pb_, fb); worst = 0.
    for i in k:
        h = t.find_nearest(Vector(pa[i]), .02)
        if h[0] is not None and not rimv.intersection(fb[h[2]]): v = Vector(pa[i]) - h[0];      # next to an open cuff or hem there is no inside
        else: continue
        worst = max(worst, th - (h[3] if v.dot(h[1]) >= 0 else -h[3]))
    return worst * 1000
def cover(inner, outer, a, b, lo, hi, sel):
    """shoot from outside at a limb or the waist: along the axis a-b, between the stations lo and hi (metres from a), the outer layer must be hit first. Returns shots, wrong first hits, least room between the layers in mm"""
    a, b = np.array(a), np.array(b); ax = (b - a) / np.linalg.norm(b - a); u = np.cross(ax, (0, 0, 1.) if abs(ax[2]) < .9 else (0, 1., 0)); u /= np.linalg.norm(u); v = np.cross(ax, u); P, F, W = [], [], []; n = 0
    for k, names in ((0, inner), (1, outer)):
        for nm in names:
            p, f, _ = (curve_mesh(O[nm]), None, None) if nm.endswith('piping') else mesh(O[nm])
            if f is None: ev = O[nm].evaluated_get(dg()); geo = ev.evaluated_geometry(); f = faces(geo.mesh)
            r = p - a; t = r @ ax; q = np.linalg.norm(r - np.outer(t, ax), axis=1); ok = (t > lo - .03) & (t < hi + .03) & (q < sel); f = [x for x in f if ok[x].all()]; P.append(p); F += [[i + n for i in x] for x in f]; W += [k] * len(f); n += len(p)
    P = np.concatenate(P); T = tree(P, F); Ti = tree(P, [f for f, w in zip(F, W) if w == 0]); To = tree(P, [f for f, w in zip(F, W) if w == 1]); shots = wrong = 0; room = 99.; edge = {}
    for i in range(120):
        d = u * math.cos(i * math.pi / 60) + v * math.sin(i * math.pi / 60); run = []
        for t in np.arange(lo, hi, .0015):
            o = Vector(a + ax * t + d * sel); h = To.ray_cast(o, Vector(-d), .2); g = Ti.ray_cast(o, Vector(-d), .2); run.append((t, h[3] if h[0] is not None and h[3] < sel else None, g[3] if g[0] is not None and g[3] < sel else None))
        cov = [x for x in run if x[1] is not None]
        if not cov: continue
        first, last = cov[0][0], cov[-1][0]      # both ends of the outer layer at this angle
        for t, h, g in run:
            if g is None or t < first or t > last: continue
            shots += 1; bad = h is None or g < h; wrong += bad
            if h is not None: room = min(room, (g - h) * 1000)
    return shots, wrong, room
@check
def layers():
    """seen from outside no under-layer comes through the layer that covers it: waistband, both cuffs, knees"""
    rest_state(); only('Jacket hem piping', 'Breeches hem piping'); out = {}; m = lambda n: np.array(bone(n).translation)
    waist = m('hips') * (1, 1, 0)
    jobs = [('breeches under jacket', ['Breeches'], ['Jacket'], waist + (0, 0, .85), waist + (0, 0, 1.05), 0., .16, .24, 4.4),
            ('cuff in gauntlet', ['Jacket', 'Jacket hem piping'], ['Glove gauntlet'], m('hand.R'), m('forearm.R'), -.04, .20, .066, 2.),
            ('wrist in left sleeve', ['Skin'], ['Jacket'], m('hand.L'), m('forearm.L'), -.04, .06, .08, 2.),
            ('sock in breeches L', ['Socks'], ['Breeches'], m('foot.L'), m('shin.L'), .28, .44, .10, 2.), ('sock in breeches R', ['Socks'], ['Breeches'], m('foot.R'), m('shin.R'), .28, .44, .10, 2.)]
    for s in (1., 0.):
        setp(fold_strength=s)
        for n, i, o, a, b, lo, hi, r, room in jobs: k, bad, g = cover(i, o, a, b, lo, hi, r); out[f'{n} @{s:g}'] = [k, bad, round(g, 2)]; need(k > 200, f'{n}: only {k} shots'); need(not bad, f'{n}: {bad} of {k} shots meet the under-layer first, fold strength {s:g}'); need(g >= room, f'{n}: only {g:.2f} mm of room')
    reset(); return out
@check
def no_penetration():
    """sword, mask, bun and sleeves stay out of the body and the suit, also with the bun and the wire at their largest"""
    rest_state(); out = {}
    pairs = [('Epee blade', x, .3) for x in ('Breeches', 'Socks', 'Jacket', 'Shoe upper.R', 'Glove')] + [('Epee bell guard', x, .3) for x in ('Breeches', 'Jacket')] + [('Mask rim', 'Jacket', 2.), ('Mask bib', 'Jacket', 2.), ('Mask rim', 'Breeches', 1.), ('Mask bib', 'Breeches', 1.), ('Skin', 'Mask rim', 2.)]
    for a, b, lim in pairs: d = depth(a, b); out[f'{a} / {b}'] = round(d, 2); need(d <= lim, f'{a} goes {d:.2f} mm into {b}')
    q = world(mesh(O['Glove'], False)[0], np.linalg.inv(np.array(O['Epee'].evaluated_get(dg()).matrix_world))); q = q[np.hypot(q[:, 0], q[:, 2]) < .055]; room = float(.1015 - q[:, 1].max()) * 1000; out['glove to guard pad'] = round(room, 2); need(room > -.5, f'a finger is {-room:.1f} mm into the hand guard')
    only('Mask mesh wires'); w = curve_mesh(O['Mask mesh wires'])[::9]
    for b, lim in (('Jacket', 1.), ('Skin', 1.5), ('Breeches', 1.)): d = depth(w, b); out[f'Mask wires / {b}'] = round(d, 2); need(d <= lim, f'mask wires go {d:.2f} mm into {b}')
    only('Bun'); jp, jf, _ = mesh(O['Jacket']); jt = tree(jp, jf)
    for b in (1., 1.5):
        setp(bun_size=b); p = curves(O['Bun'])[0][::7]; d = min(jt.find_nearest(Vector(q))[3] for q in p) * 1000; out[f'bun {b:g} to collar'] = round(d, 1); need(d > 2., f'bun size {b}: {d:.1f} mm from the collar')
    reset(); return out
@check
def set_parts():
    """fixed set pieces do not run into each other; lamps sit on the housing; soles stand on the piste"""
    bpy.context.scene.frame_set(1); S = [o for o in D.collections['Set'].objects if o.type == 'MESH' and not o.name.startswith('Hit lamp')]; B = {o.name: mesh(o, False)[0] for o in S}; worst = 0
    for i, a in enumerate(S):
        for b in S[i + 1:]:
            p, q = B[a.name], B[b.name]; d = float((np.minimum(p.max(0), q.max(0)) - np.maximum(p.min(0), q.min(0))).min()) * 1000; worst = max(worst, d); need(d <= .35, f'{a.name} is {d:.2f} mm inside {b.name}')
    h = B['Scoring apparatus']
    for n in ('Hit lamp lit', 'Hit lamp dark'): p = mesh(O[n], False)[0]; need(p[:, 0].min() > h[:, 0].min() and p[:, 0].max() < h[:, 0].max() and p[:, 2].min() > h[:, 2].min() and p[:, 2].max() < h[:, 2].max() and abs(p[:, 1].max() - h[:, 1].min()) < .004, f'{n} is off the housing')
    top = max(B[f'Piste plate {i}'][:, 2].max() for i in range(1, 5)); z = {}
    for s in 'LR': p = mesh(O['Shoe sole.' + s], False)[0]; z[s] = round((p[:, 2].min() - top) * 1000, 2); need(-1.2 <= z[s] <= 1.5, f'sole {s} is {z[s]} mm above the piste'); need(p[:, 0].min() > -.75 and p[:, 0].max() < .75, 'off the piste')
    return {'deepest_mm': round(max(worst, 0), 3), 'soles_mm': z}
@check
def mask_wire():
    """wire thickness is real geometry"""
    only('Mask mesh wires')
    rest_state(); out = {}
    for w in (1., .5, 1.8):
        setp(mask_wire_mm=w); p = curve_mesh(O['Mask mesh wires']); need(len(p) == EXPECT['wire_verts'], f'{len(p)} wire vertices'); r = p.reshape(-1, 6, 3); d = np.linalg.norm(r[:, 0] - r[:, 3], axis=1) * 1000; near(float(np.median(d)), w, .01, f'mask_wire_mm {w}'); near(float(d.min()), w, .03 * w + .01, 'thinnest wire'); out[f'{w:g}'] = round(float(np.median(d)), 3)
    reset(); return out
# ------------------------------------------------------------------ suit
def bare(ob, key):
    """the garment before skinning: shape keys only"""
    st = [(m, m.show_viewport) for m in ob.modifiers]
    for m, _ in st: m.show_viewport = False
    upd(); e = ob.evaluated_get(dg()); p = cos(e.data.vertices)
    for m, v in st: m.show_viewport = v
    return p
@check
def folds():
    """fold strength 0 gives the flat pattern back, 1 the drape, one half the middle"""
    rest_state(); out = {}
    for n in ('Jacket', 'Breeches'):
        o = O[n]; kb = o.data.shape_keys.key_blocks; b0, b1 = cos(kb['Basis'].data), cos(kb['Folds'].data); need(float(np.abs(b0 - cos(o.data.vertices)).max()) < 1e-6, n + ': basis differs from the mesh')
        for s in (0., .5, 1.): setp(fold_strength=s); e = np.linalg.norm(bare(o, s) - (b0 + (b1 - b0) * s), axis=1).max() * 1000; need(e < .02, f'{n}: strength {s} is {e:.3f} mm off')
        m = np.linalg.norm(b1 - b0, axis=1) * 1000; near(m.mean(), EXPECT['fold_mm'][n][0], .05, n + ' mean fold'); near(m.max(), EXPECT['fold_mm'][n][1], .2, n + ' largest fold'); near(float(np.abs(b0).sum()), EXPECT['fold_mm'][n][2], .01, n + ' pattern'); out[n] = [round(float(m.mean()), 2), round(float(m.max()), 2)]
    reset(); return out
@check
def breath():
    """the chest gets bigger, not the whole suit"""
    rest_state(); a = mesh(O['Jacket'], False)[0]; setp(breath=1.); b = mesh(O['Jacket'], False)[0]; reset(); d = np.linalg.norm(b - a, axis=1) * 1000; z = a[:, 2]; c = d[(z > 1.18) & (z < 1.30) & (np.abs(a[:, 0]) < .12) & (a[:, 1] < 0)].mean(); h = d[z < .95].mean(); need(c > 3. and h < 1., f'chest {c:.2f} mm, hem {h:.2f} mm'); return {'chest_mm': round(float(c), 2), 'hem_mm': round(float(h), 2)}
@check
def drape_lab():
    """run the cloth again and compare with the stored drape; the stored drape is the Folds key in the held pose"""
    lab = D.scenes['Drape Lab']; vl = lab.view_layers[0]; out = {}; rest_state(); L = {'Jacket': O['Lab jacket'], 'Breeches': O['Lab breeches']}; T = {'Jacket': (1.0, 8.), 'Breeches': (1.0, 8.)}
    for n, lb in L.items():
        g = O[n]; st = [(m, m.show_viewport) for m in g.modifiers]
        for m, _ in st: m.show_viewport = m.type == 'ARMATURE'
        upd(); a = mesh(g, False)[0]
        for m, v in st: m.show_viewport = v
        s = cos(lb.data.attributes['stored_drape'].data, 3, 'vector'); d = np.linalg.norm(a - s, axis=1).max() * 1000; need(d < .1, f'{n}: Folds key and stored drape differ by {d:.2f} mm'); out[n + ' key mm'] = round(float(d), 3); mv = np.linalg.norm(cos(lb.data.vertices) - s, axis=1).mean() * 1000; need(mv > 2, n + ': the stored drape is just the start shape')
    for lb in L.values():      # drop any stored cache: the cloth has to be computed, not read back
        s = lb.modifiers['Cloth'].settings; q = s.quality; s.quality = q + 1; s.quality = q
    upd(); t = time.time()
    for f in range(lab.frame_start, lab.frame_end + 1): lab.frame_set(f)
    for n, lb in L.items():
        p = cos(lb.evaluated_get(vl.depsgraph).data.vertices); s = cos(lb.data.attributes['stored_drape'].data, 3, 'vector'); need(len(p) == len(s), n + ' vertex count'); d = np.linalg.norm(p - s, axis=1) * 1000; out[n + ' rerun mm'] = [round(float(d.mean()), 3), round(float(d.max()), 3)]; need(d.mean() <= T[n][0] and d.max() <= T[n][1], f'{n}: rerun differs by {d.mean():.2f} mean, {d.max():.2f} max mm')
    out['seconds'] = round(time.time() - t, 1); need(out['seconds'] > 1, 'the cloth was read from a cache'); return out
@check
def no_hidden_body():
    """skin exists only where it shows: head, upper neck, left hand. The Drape Lab dummy is a smooth mannequin"""
    d = SKIN.data; need((len(d.vertices), len(d.polygons)) == tuple(EXPECT['skin_topology']), f'skin has {len(d.vertices)} vertices'); p = cos(d.shape_keys.key_blocks['Basis'].data) if d.shape_keys else cos(d.vertices)
    head = p[:, 2] > EXPECT['skin_zones']['head_z']; h = EXPECT['skin_zones']['hand']; hand = ((p > np.array(h[0]) - .001) & (p < np.array(h[1]) + .001)).all(1); need((head | hand).all(), f'{int((~(head|hand)).sum())} skin vertices under the clothes')
    for o in O:
        if o.type == 'MESH' and o.name not in ('Lab mannequin', 'Skin') and len(o.data.vertices) > 100 and o.dimensions.z > 1.2 and not o.name.startswith(('Backdrop', 'Hall')): raise Bad(f'{o.name} looks like a body')
    m = O['Lab mannequin']; need(len(m.data.vertices) == EXPECT['mannequin'] and not any(x.type == 'MULTIRES' for x in m.modifiers), 'mannequin replaced'); return {'skin_faces': len(d.polygons)}
@check
def skin_native():
    """sculpted detail is live multires with shape keys, not an applied mesh"""
    md = SKIN.modifiers['Multires']; need(md.total_levels == 3 and md.render_levels == 3, 'multires levels'); old = md.levels; n = []
    for l in (0, 3): md.levels = l; upd(); n.append(len(mesh(SKIN, False)[0]))
    md.levels = old; upd(); need(n[1] > 50 * n[0], f'multires adds nothing: {n}'); return {'cage': n[0], 'sculpt': n[1]}
# ------------------------------------------------------------------ animation
@check
def loop():
    """frame 1 and the frame after the last are the same picture; the parts that should move do"""
    sc = bpy.context.scene; names = ('Skin', 'Jacket', 'Breeches', 'Epee tip', 'Mask rim', 'Iris.L', 'Iris.R', 'Shoe sole.L', 'Shoe sole.R')
    def snap(f): sc.frame_set(f); return {n: mesh(O[n], False)[0] for n in names}
    a, b = snap(1), snap(FRAMES + 1); w = max(np.linalg.norm(a[n] - b[n], axis=1).max() for n in names) * 1000; need(w <= .05, f'loop does not close: {w:.3f} mm'); q = snap(FRAMES); st = max(np.linalg.norm(q[n] - b[n], axis=1).max() for n in names) * 1000; need(st < 12, f'jump of {st:.1f} mm at the seam'); return {'seam_mm': round(float(w), 4), 'last_step_mm': round(float(st), 2)}
@check
def performance():
    """feet do not slide, the tip sways a little, one blink, the gaze comes back, three breaths"""
    sc = bpy.context.scene; foot = 0; tip = []; bl = []; gz_ = []; br_ = []; ref = None
    for f in range(1, FRAMES + 1):
        sc.frame_set(f); bl.append((CT['blink_L'], CT['blink_R'])); br_.append(CT['breath']); 
        if f % 6 == 1 or f > 108:
            P = [mesh(O['Shoe sole.' + s], False)[0] for s in 'LR']; ref = ref or P; foot = max([foot] + [np.linalg.norm(p - r, axis=1).max() * 1000 for p, r in zip(P, ref)]); tip.append(mesh(O['Epee tip'], False)[0].mean(0)); gz_.append(eye_local(eye_axis('L')[1])[0])
    need(foot <= 1., f'feet slide {foot:.2f} mm'); tip = np.array(tip); sw = float(np.linalg.norm(tip.max(0) - tip.min(0))) * 1000; need(1.5 < sw < 40, f'tip moves {sw:.1f} mm')
    for i in (0, 1): v = np.array([b[i] for b in bl]); n = int(((v[1:] >= .9) & (v[:-1] < .9)).sum()); need(n == 1 and v.max() > .995, f'{n} blinks'); need((v > .02).sum() <= 22, 'blink too long')
    v = np.array(br_); n = int(((v[1:] >= .5) & (v[:-1] < .5)).sum()); need(n == 3, f'{n} breaths'); g = max(gz_) - min(gz_); need(g > 12, f'gaze travels {g:.1f} deg'); return {'feet_mm': round(float(foot), 3), 'tip_mm': round(sw, 1), 'gaze_travel_deg': round(g, 1), 'breaths': n, 'blinks': 1}
@check
def limbs():
    """hands and feet follow their control bones through IK"""
    rest_state(); out = {}
    for c, t, d in (('CTL_hand.R', 'hand.R', (0, -.03, .03)), ('CTL_hand.L', 'hand.L', (0, -.03, .02)), ('CTL_foot.L', 'foot.L', (0, -.05, .06)), ('CTL_foot.R', 'foot.R', (0, -.05, .06))):
        b = RIG.pose.bones[c]; m = b.matrix.copy(); b.matrix = Matrix.Translation(d) @ m; upd(); e = (RIG.pose.bones[t].matrix.translation - RIG.pose.bones[c].matrix.translation).length * 1000; mv = (RIG.pose.bones[c].matrix.translation - m.translation).length * 1000; b.matrix = m; upd(); need(mv > 20 and e < 1., f'{t} misses its control by {e:.2f} mm'); out[t] = round(e, 3)
    return out
# ------------------------------------------------------------------ run
def main():
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if a == ['--list']: print('\n'.join(CHECKS)); finish(True, {'listed': len(CHECKS)})
    wanted = None
    if a:
        if a[0] != '--only' or len(a) != 2 or not a[1].strip(): finish(False, {'error': 'usage: -- --only name[,name]', 'checks': list(CHECKS)})
        wanted = [x.strip() for x in a[1].split(',')]; bad = [x for x in wanted if x not in CHECKS]
        if bad: finish(False, {'error': f'unknown check {bad}', 'checks': list(CHECKS)})
    if not bpy.data.filepath: finish(False, {'error': 'open the .blend first'})
    if not all((CT, GZ, RIG, SKIN)): finish(False, {'error': 'CONTROLS, GAZE, Rig or Skin is missing'})
    sc = D.scenes.get('The Fifteenth Touch')
    if sc and bpy.context.window: bpy.context.window.scene = sc
    res, fail = {}, {}
    OFF.update((o.name, m.name) for o in O for m in o.modifiers if not m.show_viewport)
    act = {o.name: (o.animation_data.action if o.animation_data else None) for o in (CT, GZ, RIG)}
    pose = {b.name: (b.location.copy(), b.rotation_quaternion.copy(), b.rotation_euler.copy(), b.scale.copy()) for b in RIG.pose.bones}; props = {k: CT[k] for k in CT.keys() if isinstance(CT[k], float)}; gz = GZ.location.copy()
    def as_saved():      # every check starts from the file as it was opened
        for b in RIG.pose.bones: b.location, b.rotation_quaternion, b.rotation_euler, b.scale = pose[b.name]
        for k, v in props.items(): CT[k] = v
        GZ.location = gz
    for n, f in CHECKS.items():
        if wanted and n not in wanted: continue
        for o in (CT, GZ, RIG):
            if o.animation_data and act[o.name]: o.animation_data.action = act[o.name]
        t = time.time()
        try: as_saved(); only(); r = f(); res[n] = r; print(f'PASS {n:16s} {time.time()-t:5.1f}s {json.dumps(r, ensure_ascii=False)}', flush=True)
        except Bad as e: fail[n] = str(e); print(f'FAIL {n:16s} {e}', flush=True)
        except Exception as e: fail[n] = f'{type(e).__name__}: {e}'; print(f'FAIL {n:16s} {type(e).__name__}: {e}', flush=True)
    finish(not fail, {'blender': bpy.app.version_string, 'checks': len(res) + len(fail), 'failed': fail} if fail else {'blender': bpy.app.version_string, 'checks': len(res), 'failed': {}})
if __name__ == '__main__' and not globals().get('AS_MODULE'): main()

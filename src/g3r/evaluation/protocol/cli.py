import argparse
from .runner import run,resolve,validate
from .geometry import make_envelope
from .adapters import build


def main():
    parser=argparse.ArgumentParser(description='Fixed GenRecon Appendix B room/object evaluation')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('run');p.add_argument('config')
    p=sub.add_parser('run-visible',help='Rigid scene ICP and input-visible evaluation, using a new output directory');p.add_argument('config')
    p=sub.add_parser('validate-visible');p.add_argument('config')
    p=sub.add_parser('validate');p.add_argument('config')
    p=sub.add_parser('from-genrecon');p.add_argument('config')
    p.add_argument('--run',action='append',required=True);p.add_argument('--name',action='append',required=True)
    p.add_argument('--branch',action='append',required=True,choices=['direct','inverse_exponential'])
    p.add_argument('--evaluation-output',required=True)
    p.add_argument('--scopes',nargs='+',choices=['room','object_scene','object_mesh'],default=['room','object_scene'])
    p.add_argument('--object-mappings',help='JSON {method_name: {GT_object_id: [mesh parts]}}; absolute paths, [] for missing objects')
    p.add_argument('--targets',help='JSON target pack containing gt, envelope, optional cameras; absolute paths')
    p.add_argument('--structure',help='SAGE GT structure mesh if not already exported')
    p.add_argument('--views',type=int,default=0,help='0 = all held-out views')
    p.add_argument('--resolution',nargs=2,type=int,metavar=('WIDTH','HEIGHT'))
    p.add_argument('--geometry-only',action='store_true');p.add_argument('--no-perceptual',action='store_true')
    p.add_argument('--legacy-protocol',action='store_true',help='Explicitly retain old unaligned/all-surface evaluation')
    p=sub.add_parser('make-envelope');p.add_argument('occupied_npz');p.add_argument('output_npz')
    args=parser.parse_args()
    if args.command in ('run-visible','validate-visible'):
        from . import observed_runner
        if args.command=='run-visible':observed_runner.run(args.config)
        else:observed_runner.validate(observed_runner.resolve(args.config));print('Visible evaluation configuration valid')
    elif args.command=='run':
        from .runner import read
        if read(args.config).get('protocol')=='input_visible_scene_rigid_v3':
            from .observed_runner import run as run_visible
            run_visible(args.config)
        else:run(args.config)
    elif args.command=='validate': validate(resolve(args.config));print('Configuration valid')
    elif args.command=='from-genrecon': build(args)
    elif args.command=='make-envelope':make_envelope(args.occupied_npz,args.output_npz)


if __name__=='__main__':main()

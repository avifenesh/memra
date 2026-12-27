import sys
root,new=sys.argv[1],sys.argv[2]
d=root+'/crates/memra-engine/src/qwen4exp_gpu/'
def sub(s,a,b,n=1):
    assert s.count(a)==n,(s.count(a),a)
    return s.replace(a,b)
open(d+'trace.rs','w').write(open(new+'/trace.rs').read())
p=root+'/crates/memra-engine/src/qwen4exp_gpu.rs'; s=open(p).read()
s=sub(s,"mod tether;\npub mod verify_conv;","mod tether;\nmod trace;\npub mod verify_conv;"); open(p,'w').write(s)
p=d+'block_draft.rs'; s=open(p).read()
s=sub(s,"""            return Err("missing Tether proposal".into());
        }
""","""            return Err("missing Tether proposal".into());
        }
        super::trace::draft(state.pos, bonus, &ids, &dist);
""")
s=sub(s,"""                return Err("invalid DFlash2 proposal".into());
            }
""","""                return Err("invalid DFlash2 proposal".into());
            }
            super::trace::draft(state.pos, bonus, &proposals, &dist);
""")
s=sub(s,"""                match dist {
                    Some(rows) => accept_soft(s, row, proposals, stops, rows)?,
                    None => accept_match(s, row, proposals, stops),
                }
""","""                super::trace::verify(s, proposals, row);
                let done = match dist {
                    Some(rows) => accept_soft(s, row, proposals, stops, rows)?,
                    None => accept_match(s, row, proposals, stops),
                };
                super::trace::commit(&done.0, done.1);
                done
""")
open(p,'w').write(s)
